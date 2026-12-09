"""Single-GPU DINO adaptation. Launch with python -m histo.train --help."""

import argparse
import copy
import hashlib
import math
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import Patches, audit, open_dataset
from .dino import ProjectionHead, dino_loss, update_teacher
from .model import Encoder, load_backbone
from .runtime import (
    device_for,
    load_checkpoint,
    new_directory,
    report,
    save_checkpoint,
    seed_all,
    sha256,
)
from .settings import Settings, asset


def optimizer_for(model, head, cfg):
    groups = []

    def add(params, lr, decay):
        params = list(params)
        if params:
            groups.append(
                {"params": params, "lr": lr, "peak_lr": lr, "weight_decay": decay}
            )

    tail = list(model.base.blocks[-2:].parameters())
    add((p for p in tail if p.ndim > 1), cfg.backbone_lr, 0.04)
    add((p for p in tail if p.ndim == 1), cfg.backbone_lr, 0.0)
    if model.prompts is not None:
        add(model.prompts.parameters(), cfg.prompt_lr, 0.0)
    add(model.lora.parameters(), cfg.lora_lr, 0.0)
    add((p for p in head.parameters() if p.ndim > 1), cfg.head_lr, 0.04)
    add((p for p in head.parameters() if p.ndim == 1), cfg.head_lr, 0.0)
    return torch.optim.AdamW(groups)


def project(encoder, head, views, hospitals, keep, device):
    # Group crops of the same size for a single batched backbone pass.
    images = torch.cat(views).to(device, non_blocking=True)
    n = len(views)
    features = encoder(images, "source", hospitals.repeat(n), keep.repeat(n))
    return head(features).reshape(n, len(hospitals), -1)


def schedule(optimizer, step, total, warmup):
    progress = (step - warmup) / max(1, total - 1 - warmup)
    for group in optimizer.param_groups:
        peak = group["peak_lr"]
        if step < warmup:
            group["lr"] = peak * (step + 1) / warmup
        else:
            group["lr"] = 1e-6 + (peak - 1e-6) * (1 + math.cos(math.pi * progress)) / 2


def run(cfg, output, workers, device, resume):
    seed_all(cfg.seed)
    ds = open_dataset(asset("WILDS_ROOT"))
    info = audit(ds)
    dataset = Patches(
        ds,
        "train",
        cfg.resolution,
        ssl=True,
        local_size=cfg.local_size,
        limit=cfg.limit,
        seed=cfg.seed,
    )
    generator = torch.Generator()
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch,
        shuffle=True,
        generator=generator,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    if not len(loader):
        raise ValueError(
            "Increase --limit or decrease --batch to produce a full microbatch"
        )
    updates = math.ceil(len(loader) / cfg.accumulation)
    total = cfg.epochs * updates
    warm = min(2 * updates, total)
    student = Encoder(load_backbone(), cfg.variant, info["sites"]).to(device)
    head = ProjectionHead(cfg.prototypes).to(device)
    teacher = copy.deepcopy(student).requires_grad_(False).eval()
    teacher_head = copy.deepcopy(head).requires_grad_(False).eval()
    opt = optimizer_for(student, head, cfg)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    center = torch.zeros(cfg.prototypes, device=device)
    metadata = {
        "config": asdict(cfg),
        "dataset": info,
        "weights_sha256": sha256(asset("DINO_WEIGHTS")),
    }
    output = Path(output)
    start, step = 0, 0
    if resume:
        saved = load_checkpoint(output / "last.pt")
        if saved["metadata"] != metadata or saved["workers"] != workers:
            raise ValueError(
                "Resume requires the original data, weights, options and worker count"
            )
        for name, module in [
            ("student", student),
            ("teacher", teacher),
            ("head", head),
            ("teacher_head", teacher_head),
            ("optimizer", opt),
            ("scaler", scaler),
        ]:
            module.load_state_dict(saved[name])
        center.copy_(saved["center"])
        start, step = saved["epoch"], saved["step"]
        del saved
    else:
        new_directory(output)
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        code_hash = hashlib.sha256()
        for file in sorted(Path(__file__).parent.glob("*.py")):
            code_hash.update(file.name.encode())
            code_hash.update(file.read_bytes())
        report(
            output,
            event="setup",
            **metadata,
            torch_version=str(torch.__version__),
            git=revision.stdout.strip(),
            source_sha256=code_hash.hexdigest(),
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if amp else None,
            encoder_trainable=sum(
                p.numel() for p in student.parameters() if p.requires_grad
            ),
            encoder_total=sum(p.numel() for p in student.parameters()),
            head_parameters=sum(p.numel() for p in head.parameters()),
        )
    for epoch in range(start, cfg.epochs):
        # Reseeding by epoch makes epoch-boundary resume independent of earlier RNG use.
        seed_all(cfg.seed + epoch)
        generator.manual_seed(cfg.seed + epoch)
        if amp:
            torch.cuda.reset_peak_memory_stats()
        began = time.monotonic()
        epoch_start_step = step
        opt.zero_grad(set_to_none=True)
        sum_logits = torch.zeros_like(center)
        count = 0
        for i, batch in enumerate(loader):
            window_start = i - i % cfg.accumulation
            window = min(cfg.accumulation, len(loader) - window_start)
            views, sites = batch["views"], batch["hospital"]
            keep = torch.rand(len(sites)) >= 0.5
            temperature = 0.04 + 0.03 * min(1.0, step / max(1, 2 * updates - 1))
            with torch.autocast(device_type=device.type, enabled=amp):
                with torch.no_grad():
                    target = project(
                        teacher, teacher_head, views[:2], sites, keep, device
                    )
                prediction = torch.cat(
                    [
                        project(student, head, crops, sites, keep, device)
                        for crops in (views[:2], views[2:])
                    ]
                )
            loss, entropy = dino_loss(prediction, target, center, temperature)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite DINO loss at epoch {epoch + 1}, batch {i}"
                )
            scaler.scale(loss / window).backward()
            sum_logits += target.float().sum((0, 1))
            count += target.shape[0] * target.shape[1]
            if i - window_start + 1 != window:
                continue
            schedule(opt, step, total, warm)
            scaler.unscale_(opt)
            if epoch == 0:
                head.prototypes.weight.grad = None
            params = [
                p for g in opt.param_groups for p in g["params"] if p.grad is not None
            ]
            norm = torch.nn.utils.clip_grad_norm_(
                params, 3.0, error_if_nonfinite=not amp
            )
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if scaler.get_scale() >= old_scale:
                momentum = (
                    1 - 0.008 * (1 + math.cos(math.pi * step / max(1, total - 1))) / 2
                )
                update_teacher(student, teacher, momentum)
                update_teacher(head, teacher_head, momentum)
                center.lerp_(sum_logits / count, 0.1)
                step += 1
                if step == 1 or step % 25 == 0:
                    report(
                        output,
                        epoch=epoch + 1,
                        step=step,
                        loss=loss.item(),
                        teacher_entropy=entropy.item(),
                        gradient_norm=norm.item(),
                    )
            else:
                report(
                    output,
                    event="fp16_overflow",
                    epoch=epoch + 1,
                    scale=scaler.get_scale(),
                )
            sum_logits.zero_()
            count = 0
        if step == epoch_start_step:
            raise FloatingPointError(
                "No successful optimizer step. Inspect FP16 overflow events."
            )
        elapsed = time.monotonic() - began
        save_checkpoint(
            output / "last.pt",
            {
                "metadata": metadata,
                "workers": workers,
                "epoch": epoch + 1,
                "step": step,
                "student": student.state_dict(),
                "teacher": teacher.state_dict(),
                "head": head.state_dict(),
                "teacher_head": teacher_head.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "center": center,
            },
        )
        report(
            output,
            event="epoch_complete",
            epoch=epoch + 1,
            seconds=elapsed,
            images_per_second=len(loader) * cfg.batch / elapsed,
            peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20 if amp else 0,
        )
    keys = {n for n, p in student.named_parameters() if p.requires_grad}
    state = {n: p.detach().cpu() for n, p in teacher.named_parameters() if n in keys}
    save_checkpoint(
        output / "encoder.pt", dict(**metadata, adaptation=state, step=step)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--variant",
        choices=["backbone", "shared", "prompts", "lora", "combined"],
        default="combined",
    )
    for key in ("epochs", "batch", "accumulation", "resolution", "limit", "seed"):
        parser.add_argument("--" + key, type=int, default=getattr(Settings, key))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    cfg = Settings(
        **{k: v for k, v in vars(a).items() if k in Settings.__dataclass_fields__}
    )
    run(cfg, a.out, a.workers, device_for(a.device), a.resume)


if __name__ == "__main__":
    main()
