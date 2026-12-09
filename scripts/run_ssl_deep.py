#!/usr/bin/env python3
"""Train all-layer deep prompts with a frozen DINOv3 backbone."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from run_ssl_smoke import SourceCropDataset, collate, encode_views
from histoprompt_lora.models.backbones import load_dinov3_vits16
from histoprompt_lora.models.prompts import DeepDomainPromptBank, DeepPromptedDINOv3
from histoprompt_lora.ssl import DINOHead, DINOLoss, DINOTrainer, load_checkpoint, save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--view-chunk-size", type=int, default=2)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--hospital-prompt-dropout", type=float, default=0.5)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)
    parser.add_argument("--output", default="output/ssl_deep_smoke/checkpoints/latest.pt")
    parser.add_argument("--resume", default="")
    args = parser.parse_args()
    if args.epochs < 0 or args.steps <= 0 or args.limit < 0 or args.batch_size <= 0:
        raise ValueError("invalid limit, steps, epochs, or batch size")
    if args.accumulation_steps <= 0 or args.workers < 0 or args.view_chunk_size <= 0:
        raise ValueError("invalid accumulation, worker, or view chunk setting")
    if not 0.0 <= args.hospital_prompt_dropout <= 1.0:
        raise ValueError("hospital-prompt-dropout must be in [0, 1]")
    if Path(args.output).expanduser().exists() and not args.resume:
        raise ValueError("output already exists; choose a new output or explicitly resume")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_enabled = args.amp and device.type == "cuda"
    dataset = SourceCropDataset(
        args.dataset_root,
        limit=args.limit,
        seed=42,
        hospital_prompt_drop_probability=args.hospital_prompt_dropout,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=True,
        collate_fn=collate,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        prefetch_factor=2 if args.workers > 0 else None,
    )

    backbone_student = load_dinov3_vits16(args.repo, args.checkpoint)
    backbone_teacher = load_dinov3_vits16(args.repo, args.checkpoint)
    student_prompt = DeepDomainPromptBank(block_count=12, source_hospitals=(0, 3, 4))
    teacher_prompt = DeepDomainPromptBank(block_count=12, source_hospitals=(0, 3, 4))
    teacher_prompt.load_state_dict(student_prompt.state_dict())
    student = DeepPromptedDINOv3(backbone_student, student_prompt).to(device)
    teacher = DeepPromptedDINOv3(backbone_teacher, teacher_prompt).to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    student_head = DINOHead().to(device)
    teacher_head = DINOHead().to(device)
    teacher_head.load_state_dict(student_head.state_dict())
    if any(parameter.requires_grad for parameter in student.backbone.parameters()):
        raise RuntimeError("deep experiment unexpectedly unfroze the backbone")
    if any(parameter.requires_grad for parameter in teacher.parameters()):
        raise RuntimeError("teacher unexpectedly has trainable parameters")

    optimizer = torch.optim.AdamW(
        list(student.prompt_bank.parameters()) + list(student_head.parameters()),
        lr=1e-3,
    )
    trainer = DINOTrainer(
        student_head=student_head,
        teacher_head=teacher_head,
        dino_loss=DINOLoss(),
        optimizer=optimizer,
        accumulation_steps=args.accumulation_steps,
        student_prompt=student.prompt_bank,
        teacher_prompt=teacher.prompt_bank,
        scaler=torch.amp.GradScaler("cuda", enabled=amp_enabled),
    )
    teacher.eval()
    student.train()
    student.backbone.eval()
    start_epoch = 0
    total_steps = 0
    resume_microstep = 0
    if args.resume:
        state = load_checkpoint(
            args.resume,
            student=student,
            teacher=teacher,
            loss=trainer.dino_loss,
            optimizer=optimizer,
            student_head=student_head,
            teacher_head=teacher_head,
            scaler=trainer.scaler,
        )
        config = state["config"]
        if config.get("prompt_depth") != "deep":
            raise ValueError("resume checkpoint is not a deep-prompt run")
        start_epoch = state["epoch"]
        total_steps = state["step"]
        resume_microstep = int(config.get("microstep", 0))
        if args.epochs <= start_epoch:
            raise ValueError("resume target epochs must exceed checkpoint epoch")

    epochs = args.epochs if args.epochs > 0 else 1
    microsteps_per_epoch = len(loader) if args.epochs > 0 else args.steps * args.accumulation_steps
    if not args.resume:
        first_epoch = 1
    elif resume_microstep >= microsteps_per_epoch or resume_microstep == 0:
        first_epoch = start_epoch + 1
    else:
        first_epoch = start_epoch
    started = time.perf_counter()
    processed_microsteps = 0
    for epoch in range(first_epoch, epochs + 1):
        dataset.seed = 42 + epoch
        iterator = iter(loader)
        skip = resume_microstep if epoch == start_epoch else 0
        for _ in range(skip):
            next(iterator)
        resume_microstep = 0
        for microstep in range(skip + 1, microsteps_per_epoch + 1):
            try:
                views, hospitals, prompt_mask = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                views, hospitals, prompt_mask = next(iterator)
            views = [view.to(device, non_blocking=True) for view in views]
            hospitals = hospitals.to(device)
            prompt_mask = prompt_mask.to(device)
            processed_microsteps += 1
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                with torch.inference_mode():
                    teacher_features = encode_views(
                        teacher, views[:2], hospitals, prompt_mask, device=device,
                        chunk_size=min(args.view_chunk_size, 2), mode="shared_and_hospital",
                    )
                student_features = encode_views(
                    student, views, hospitals, prompt_mask, device=device,
                    chunk_size=args.view_chunk_size, mode="shared_and_hospital",
                )
                loss = trainer.train_batch(student_features, teacher_features)
            if microstep % args.accumulation_steps == 0:
                total_steps += 1
                if total_steps % 10 == 0:
                    elapsed = time.perf_counter() - started
                    print(f"epoch: {epoch} step: {total_steps} loss: {loss:.6f} "
                          f"microsteps/s: {processed_microsteps / max(elapsed, 1e-6):.3f}")
                if total_steps % args.checkpoint_interval == 0:
                    save_checkpoint(
                        args.output, student=student, teacher=teacher, loss=trainer.dino_loss,
                        optimizer=optimizer, student_head=student_head, teacher_head=teacher_head,
                        scaler=trainer.scaler, epoch=epoch, step=total_steps,
                        config={"prompt_depth": "deep", "block_count": 12,
                                "strict_hospital_updates": True,
                                "split": "source_train", "prompt_mode": "shared_and_hospital",
                                "hospital_prompt_dropout": args.hospital_prompt_dropout,
                                "batch_size": args.batch_size, "accumulation_steps": args.accumulation_steps,
                                "limit": args.limit, "epochs": args.epochs, "microstep": microstep},
                    )
        trainer.flush()
        if args.epochs > 0:
            epoch_path = Path(args.output).expanduser().with_name(f"epoch_{epoch:03d}.pt")
            save_checkpoint(
                epoch_path, student=student, teacher=teacher, loss=trainer.dino_loss,
                optimizer=optimizer, student_head=student_head, teacher_head=teacher_head,
                scaler=trainer.scaler, epoch=epoch, step=total_steps,
                config={"prompt_depth": "deep", "block_count": 12,
                        "strict_hospital_updates": True,
                        "split": "source_train", "prompt_mode": "shared_and_hospital",
                        "hospital_prompt_dropout": args.hospital_prompt_dropout,
                        "batch_size": args.batch_size, "accumulation_steps": args.accumulation_steps,
                        "limit": args.limit, "epochs": args.epochs, "microstep": microsteps_per_epoch},
            )
    save_checkpoint(
        args.output, student=student, teacher=teacher, loss=trainer.dino_loss,
        optimizer=optimizer, student_head=student_head, teacher_head=teacher_head,
        scaler=trainer.scaler, epoch=epochs, step=total_steps,
        config={"prompt_depth": "deep", "block_count": 12,
                "strict_hospital_updates": True,
                "split": "source_train", "prompt_mode": "shared_and_hospital",
                "hospital_prompt_dropout": args.hospital_prompt_dropout,
                "batch_size": args.batch_size, "accumulation_steps": args.accumulation_steps,
                "limit": args.limit, "epochs": args.epochs, "microstep": microsteps_per_epoch},
    )
    print(f"completed deep-prompt SSL run: {epochs} epoch(s), {total_steps} optimizer steps")
    print(f"checkpoint: {Path(args.output).expanduser()}")


if __name__ == "__main__":
    main()
