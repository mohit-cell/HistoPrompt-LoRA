"""Verify synthetic DINO accumulation and checkpoint/resume equivalence."""

from __future__ import annotations

import argparse
import copy
import tempfile
from pathlib import Path

import torch

from histoprompt_lora.ssl import DINOHead, DINOLoss, DINOTrainer, load_checkpoint, save_checkpoint


def make_trainer() -> DINOTrainer:
    student = DINOHead(hidden_dim=32, bottleneck_dim=16, prototypes=32)
    teacher = copy.deepcopy(student)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    return DINOTrainer(student_head=student, teacher_head=teacher,
                       dino_loss=DINOLoss(prototypes=32), optimizer=optimizer,
                       ema_momentum=0.9, accumulation_steps=2), student, teacher, optimizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(7)
    batches = [([torch.randn(4, 384, device=device) for _ in range(8)],
                [torch.randn(4, 384, device=device) for _ in range(2)]) for _ in range(4)]

    # Both trajectories must start from byte-identical student/teacher weights.
    torch.manual_seed(11)
    full, full_student, full_teacher, full_optimizer = make_trainer()
    full_student.to(device); full_teacher.to(device)
    for student_features, teacher_features in batches:
        full.train_batch(student_features, teacher_features)
    full.flush()

    torch.manual_seed(11)
    resumed, resumed_student, resumed_teacher, resumed_optimizer = make_trainer()
    resumed_student.to(device); resumed_teacher.to(device)
    for student_features, teacher_features in batches[:2]:
        resumed.train_batch(student_features, teacher_features)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "latest.pt"
        save_checkpoint(checkpoint, student=resumed_student, teacher=resumed_teacher,
                        loss=resumed.dino_loss, optimizer=resumed_optimizer, epoch=0, step=2)
        loaded = make_trainer()
        loaded_trainer, loaded_student, loaded_teacher, loaded_optimizer = loaded
        loaded_student.to(device); loaded_teacher.to(device)
        load_checkpoint(checkpoint, student=loaded_student, teacher=loaded_teacher,
                        loss=loaded_trainer.dino_loss, optimizer=loaded_optimizer)
        for student_features, teacher_features in batches[2:]:
            loaded_trainer.train_batch(student_features, teacher_features)
        loaded_trainer.flush()
    max_difference = max((full_student.state_dict()[name] - loaded_student.state_dict()[name]).abs().max().item()
                         for name in full_student.state_dict())
    print(f"max parameter difference: {max_difference}")
    print(f"resume equivalent: {max_difference < 1e-6}")
    if max_difference >= 1e-6:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
