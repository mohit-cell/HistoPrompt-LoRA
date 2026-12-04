#!/usr/bin/env python3
"""Run one synthetic DINO student step and teacher EMA update."""

from __future__ import annotations

import argparse
import copy

import torch

from histoprompt_lora.ssl import DINOHead, DINOLoss, ema_update


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    student = DINOHead(prototypes=128).to(device)
    teacher = copy.deepcopy(student).to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    loss_fn = DINOLoss(prototypes=128).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    student_features = [torch.randn(4, 384, device=device) for _ in range(8)]
    teacher_features = [torch.randn(4, 384, device=device) for _ in range(2)]
    student_logits = [student(features) for features in student_features]
    with torch.no_grad():
        teacher_logits = [teacher(features) for features in teacher_features]
    loss = loss_fn(student_logits, teacher_logits)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    ema_update(teacher, student, momentum=0.996)
    print("loss:", float(loss.detach().cpu()))
    print("finite loss:", bool(torch.isfinite(loss)))
    print("teacher gradients:", any(parameter.grad is not None for parameter in teacher.parameters()))
    print("pair count: 14")


if __name__ == "__main__":
    main()
