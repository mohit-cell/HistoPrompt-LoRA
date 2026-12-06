"""Small deterministic DINO trainer used by the Phase 6 synthetic gate."""

from __future__ import annotations

from typing import Any

from .ema import ema_update


class DINOTrainer:
    """Optimize student head/prompts while keeping the teacher detached."""

    def __init__(self, *, student_head: Any, teacher_head: Any, dino_loss: Any,
                 optimizer: Any, ema_momentum: float = 0.996,
                 accumulation_steps: int = 1, clip_grad_norm: float | None = 3.0,
                 student_prompt: Any | None = None, teacher_prompt: Any | None = None,
                 scaler: Any | None = None,
                 student_blocks: Any | None = None, teacher_blocks: Any | None = None) -> None:
        if (student_blocks is None) != (teacher_blocks is None):
            raise ValueError("student_blocks and teacher_blocks must be provided together")
        self.student_blocks, self.teacher_blocks = student_blocks, teacher_blocks
        if accumulation_steps <= 0:
            raise ValueError("accumulation_steps must be positive")
        if not 0 <= ema_momentum <= 1:
            raise ValueError("ema_momentum must be in [0, 1]")
        self.student_head, self.teacher_head = student_head, teacher_head
        self.student_prompt, self.teacher_prompt = student_prompt, teacher_prompt
        if (student_prompt is None) != (teacher_prompt is None):
            raise ValueError("student_prompt and teacher_prompt must be provided together")
        self.dino_loss, self.optimizer = dino_loss, optimizer
        self.scaler = scaler
        self.ema_momentum = ema_momentum
        self.accumulation_steps = accumulation_steps
        self.clip_grad_norm = clip_grad_norm
        self._pending_steps = 0
        self.optimizer.zero_grad(set_to_none=True)
        for parameter in self.teacher_head.parameters():
            parameter.requires_grad_(False)

    def train_batch(self, student_features: Any, teacher_features: Any) -> float:
        """Consume eight student and two teacher feature tensors; return loss."""
        if len(student_features) != 8 or len(teacher_features) != 2:
            raise ValueError("expected eight student and two teacher views")
        # Loss buffers (notably the centering vector) must share the model device
        # after a caller moves the heads to CUDA.
        student_parameter = next(self.student_head.parameters(), None)
        if student_parameter is not None and hasattr(self.dino_loss, "center"):
            if self.dino_loss.center.device != student_parameter.device:
                self.dino_loss.to(student_parameter.device)
        student_logits = [self.student_head(features) for features in student_features]
        with __import__("torch").no_grad():
            teacher_logits = [self.teacher_head(features) for features in teacher_features]
        loss = self.dino_loss(student_logits, teacher_logits)
        if not __import__("torch").isfinite(loss).item():
            raise FloatingPointError("DINO loss became non-finite")
        scaled_loss = loss / self.accumulation_steps
        if self.scaler is not None:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        self._pending_steps += 1
        if self._pending_steps >= self.accumulation_steps:
            self.optimizer_step()
        return float(loss.detach().cpu())

    def optimizer_step(self) -> None:
        torch = __import__("torch")
        finite_gradients = True
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
            finite_gradients = all(
                torch.isfinite(parameter.grad).all().item()
                for group in self.optimizer.param_groups
                for parameter in group["params"]
                if parameter.grad is not None
            )
        if self.clip_grad_norm is not None:
            parameters = [
                parameter
                for group in self.optimizer.param_groups
                for parameter in group["params"]
                if parameter.grad is not None
            ]
            if parameters:
                torch.nn.utils.clip_grad_norm_(parameters, self.clip_grad_norm)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        # If AMP skipped an overflowed step, keep teacher/student EMA states in
        # sync with the unchanged student rather than advancing the teacher.
        if finite_gradients:
            if self.student_blocks is not None:
                ema_update(self.teacher_blocks, self.student_blocks, self.ema_momentum)
            ema_update(self.teacher_head, self.student_head, self.ema_momentum)
            if self.student_prompt is not None:
                if getattr(self.student_prompt, "strict_updates", False):
                    # Separate Parameters retain grad=None when absent from the
                    # entire accumulation window. AdamW skips these parameters,
                    # including momentum, weight decay, and per-bank step state.
                    with torch.no_grad():
                        for name, target in self.teacher_prompt.named_parameters():
                            source = dict(self.student_prompt.named_parameters())[name]
                            if source.grad is not None:
                                target.mul_(self.ema_momentum).add_(source, alpha=1-self.ema_momentum)
                else:
                    ema_update(self.teacher_prompt, self.student_prompt, self.ema_momentum)
        self.optimizer.zero_grad(set_to_none=True)
        self._pending_steps = 0

    def flush(self) -> None:
        """Apply a final partial accumulation window at epoch end."""
        if self._pending_steps:
            self.optimizer_step()
