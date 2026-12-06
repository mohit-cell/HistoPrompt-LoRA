"""Small source-train-only real-data DINO prompt adaptation smoke test."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.transforms.functional import pil_to_tensor

from histoprompt_lora.data.camelyon17 import Camelyon17Metadata
from histoprompt_lora.data.transforms import MultiCropConfig, make_multicrop_views, view_seed
from histoprompt_lora.models.backbones import load_dinov3_vits16
from histoprompt_lora.models.prompts import DomainPromptBank, PromptedDINOv3
from histoprompt_lora.ssl import DINOHead, DINOLoss, DINOTrainer, save_checkpoint


MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


class SourceCropDataset(Dataset):
    def __init__(self, root: str | Path, *, limit: int, seed: int,
                 hospital_prompt_drop_probability: float = 0.5) -> None:
        records = list(Camelyon17Metadata(root).ssl_records())
        self.records = records if limit <= 0 else records[:limit]
        self.config = MultiCropConfig()
        self.seed = seed
        if not 0.0 <= hospital_prompt_drop_probability <= 1.0:
            raise ValueError("hospital-prompt drop probability must be in [0, 1]")
        self.hospital_prompt_drop_probability = hospital_prompt_drop_probability

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        from PIL import Image
        with Image.open(record.image_path) as image:
            views = make_multicrop_views(image, record.sample_id, self.config, base_seed=self.seed)
        tensors = tuple((pil_to_tensor(view).float() / 255.0 - MEAN) / STD for view in views)
        import random
        drop_rng = random.Random(view_seed(record.sample_id, 8, base_seed=self.seed))
        keep_hospital_prompt = drop_rng.random() >= self.hospital_prompt_drop_probability
        # Tumor labels are intentionally not returned to the SSL caller.
        return {"views": tensors, "hospital_id": record.center,
                "hospital_prompt_keep": keep_hospital_prompt, "sample_id": record.sample_id}


def collate(batch: list[dict[str, object]]) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    views = [torch.stack([item["views"][view] for item in batch]) for view in range(8)]  # type: ignore[index]
    hospitals = torch.tensor([item["hospital_id"] for item in batch], dtype=torch.long)
    prompt_mask = torch.tensor([item["hospital_prompt_keep"] for item in batch], dtype=torch.bool)
    return views, hospitals, prompt_mask


def encode_views(model: torch.nn.Module, views: list[torch.Tensor], hospitals: torch.Tensor,
                 hospital_prompt_mask: torch.Tensor, *, device: torch.device,
                 chunk_size: int, mode: str) -> list[torch.Tensor]:
    """Encode view groups in larger batches to reduce Python/kernel-launch overhead."""
    outputs: list[torch.Tensor] = []
    for start in range(0, len(views), chunk_size):
        chunk = views[start : start + chunk_size]
        images = torch.cat(chunk, dim=0)
        routed_hospitals = hospitals.repeat(len(chunk))
        routed_mask = hospital_prompt_mask.repeat(len(chunk))
        result = model(images.to(device, non_blocking=True), routed_hospitals.to(device, non_blocking=True),
                       mode=mode, hospital_prompt_mask=routed_mask.to(device, non_blocking=True))
        outputs.extend(result["x_norm_clstoken"].chunk(len(chunk), dim=0))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone-mode", choices=("frozen", "last_two"), default="frozen")
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--steps", type=int, default=100, help="optimizer steps for smoke mode")
    parser.add_argument("--epochs", type=int, default=0, help="full source-train epochs; overrides --steps when positive")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--view-chunk-size", type=int, default=2,
                        help="number of views encoded together; increase only after a memory smoke test")
    parser.add_argument("--amp", action="store_true",
                        help="use CUDA float16 autocast for the forward/loss path")
    parser.add_argument("--output", default="output/ssl_smoke/checkpoints/latest.pt")
    parser.add_argument("--resume", default="")
    parser.add_argument("--checkpoint-interval", type=int, default=1000,
                        help="save latest.pt every N optimizer steps")
    parser.add_argument("--hospital-prompt-dropout", type=float, default=0.5,
                        help="per-image probability of omitting hospital-specific prompts")
    args = parser.parse_args()
    if args.backbone_lr <= 0:
        raise ValueError("backbone-lr must be positive")
    if args.backbone_mode == "last_two" and args.output == "output/ssl_smoke/checkpoints/latest.pt":
        raise ValueError("last_two requires an explicit new --output path")
    if not args.resume and Path(args.output).expanduser().exists():
        raise ValueError("output already exists; choose a new run directory or explicitly resume")
    experiment_config = {"backbone_mode": args.backbone_mode, "backbone_lr": args.backbone_lr,
                         "strict_hospital_updates": True, "batch_size": args.batch_size,
                         "accumulation_steps": args.accumulation_steps, "limit": args.limit}
    if args.resume:
        saved_config = torch.load(args.resume, map_location="cpu", weights_only=False).get("config", {})
        if not saved_config.get("strict_hospital_updates", False):
            raise ValueError("legacy optimizer uses packed hospital banks; start a new strict-update run")
        expected_resume_config = {
            "backbone_mode": args.backbone_mode,
            "backbone_lr": args.backbone_lr,
            "hospital_prompt_dropout": args.hospital_prompt_dropout,
            "batch_size": args.batch_size,
            "accumulation_steps": args.accumulation_steps,
            "limit": args.limit,
        }
        mismatches = [name for name, value in expected_resume_config.items()
                      if saved_config.get(name) != value]
        if mismatches:
            joined = ", ".join(mismatches)
            raise ValueError(f"resume configuration differs ({joined}); start a new experiment from pretrained weights")
    if (args.limit < 0 or args.steps <= 0 or args.epochs < 0 or args.batch_size <= 0
            or args.workers < 0 or args.view_chunk_size <= 0 or args.checkpoint_interval <= 0
            or not 0.0 <= args.hospital_prompt_dropout <= 1.0):
        raise ValueError("invalid limit/workers/steps/epochs/batch/chunk/checkpoint/dropout setting")
    distributed = "LOCAL_RANK" in __import__("os").environ
    rank = int(__import__("os").environ.get("RANK", "0"))
    local_rank = int(__import__("os").environ.get("LOCAL_RANK", "0"))
    world_size = int(__import__("os").environ.get("WORLD_SIZE", "1"))
    if distributed:
        torch.distributed.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_enabled = args.amp and device.type == "cuda"
    dataset = SourceCropDataset(
        args.dataset_root, limit=args.limit, seed=42,
        hospital_prompt_drop_probability=args.hospital_prompt_dropout,
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, sampler=sampler, drop_last=True,
                        collate_fn=collate, num_workers=args.workers,
                        persistent_workers=False, pin_memory=device.type == "cuda",
                        prefetch_factor=2 if args.workers > 0 else None)
    backbone_student = load_dinov3_vits16(args.repo, args.checkpoint)
    backbone_teacher = load_dinov3_vits16(args.repo, args.checkpoint)
    prompt_student = DomainPromptBank(source_hospitals=(0, 3, 4), strict_updates=True)
    prompt_teacher = DomainPromptBank(source_hospitals=(0, 3, 4), strict_updates=True)
    prompt_teacher.load_state_dict(prompt_student.state_dict())
    student = PromptedDINOv3(backbone_student, prompt_student,
                            train_last_two=args.backbone_mode == "last_two").to(device)
    teacher = PromptedDINOv3(backbone_teacher, prompt_teacher).to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    student_head = DINOHead().to(device)
    teacher_head = DINOHead().to(device)
    teacher_head.load_state_dict(student_head.state_dict())
    for name, parameter in student.backbone.named_parameters():
        expected = args.backbone_mode == "last_two" and name.startswith(("blocks.10.", "blocks.11."))
        if parameter.requires_grad != expected:
            raise RuntimeError(f"incorrect trainability: {name}")
    if any(parameter.requires_grad for parameter in teacher.parameters()):
        raise RuntimeError("teacher unexpectedly has trainable parameters")
    student_ddp = DistributedDataParallel(student, device_ids=[local_rank], find_unused_parameters=True) if distributed else student
    student_head_ddp = DistributedDataParallel(student_head, device_ids=[local_rank]) if distributed else student_head
    groups = [{"params": list(student.prompt_bank.parameters()) + list(student_head_ddp.parameters()), "lr": 1e-3}]
    if args.backbone_mode == "last_two":
        groups.append({"params": list(student.backbone.blocks[10:].parameters()), "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(groups)
    optimizer_parameter_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    if any(id(parameter) in optimizer_parameter_ids for parameter in student.backbone.parameters() if not parameter.requires_grad):
        raise RuntimeError("frozen backbone parameter entered the optimizer")
    trainer = DINOTrainer(student_head=student_head_ddp, teacher_head=teacher_head,
                          dino_loss=DINOLoss(), optimizer=optimizer,
                          accumulation_steps=args.accumulation_steps,
                          student_prompt=student.prompt_bank, teacher_prompt=teacher.prompt_bank,
                          student_blocks=student.backbone.blocks[10:] if args.backbone_mode == "last_two" else None,
                          teacher_blocks=teacher.backbone.blocks[10:] if args.backbone_mode == "last_two" else None,
                          scaler=torch.amp.GradScaler("cuda", enabled=amp_enabled))
    teacher.eval(); student_ddp.train()
    # Frozen DINOv3 remains in evaluation mode; only prompt/head parameters train.
    student.backbone.eval()
    start_epoch = 0
    total_optimizer_steps = 0
    resume_microstep = 0
    started = time.perf_counter()
    processed_microsteps = 0
    if args.resume:
        from histoprompt_lora.ssl import load_checkpoint
        state = load_checkpoint(args.resume, student=student, teacher=teacher, loss=trainer.dino_loss, optimizer=optimizer,
                                student_head=student_head, teacher_head=teacher_head, scaler=trainer.scaler)
        start_epoch = state["epoch"]
        total_optimizer_steps = state["step"]
        resume_microstep = int(state["config"].get("microstep", 0))
        if args.epochs <= start_epoch:
            raise ValueError(f"resume checkpoint is at epoch {start_epoch}; --epochs must be greater")
    epochs = args.epochs if args.epochs > 0 else 1
    microsteps_per_epoch = (len(loader) if args.epochs > 0 else args.steps * args.accumulation_steps)
    if resume_microstep >= microsteps_per_epoch:
        # The checkpoint is an epoch-boundary state; continue with the next epoch.
        first_epoch = start_epoch + 1
        resume_microstep = 0
    elif resume_microstep:
        # Resume inside the saved epoch after skipping consumed batches.
        first_epoch = start_epoch
    else:
        # Legacy/epoch-boundary checkpoints without a microstep marker.
        first_epoch = start_epoch + 1
    for epoch in range(first_epoch, epochs + 1):
        sampler.set_epoch(epoch)
        # Keep augmentations reproducible but change them between epochs. With
        # non-persistent workers, each new iterator receives this seed value.
        dataset.seed = 42 + epoch
        iterator = iter(loader)
        skip_microsteps = resume_microstep if epoch == start_epoch else 0
        for _ in range(skip_microsteps):
            next(iterator)
        resume_microstep = 0
        for microstep in range(skip_microsteps + 1, microsteps_per_epoch + 1):
            try:
                views, hospitals, hospital_prompt_mask = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                views, hospitals, hospital_prompt_mask = next(iterator)
            views = [view.to(device, non_blocking=True) for view in views]
            hospitals = hospitals.to(device)
            hospital_prompt_mask = hospital_prompt_mask.to(device)
            processed_microsteps += 1
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                with torch.inference_mode():
                    teacher_features = encode_views(
                        teacher, views[:2], hospitals, hospital_prompt_mask, device=device,
                        chunk_size=min(args.view_chunk_size, 2), mode="shared_and_hospital",
                    )
                student_features = encode_views(
                    student_ddp, views, hospitals, hospital_prompt_mask, device=device,
                    chunk_size=args.view_chunk_size, mode="shared_and_hospital",
                )
                loss = trainer.train_batch(student_features, teacher_features)
            if microstep % args.accumulation_steps == 0:
                total_optimizer_steps += 1
                if total_optimizer_steps % 10 == 0:
                    elapsed = time.perf_counter() - started
                    print(f"epoch: {epoch} step: {total_optimizer_steps} loss: {loss:.6f} "
                          f"microsteps/s: {processed_microsteps / max(elapsed, 1e-6):.3f}")
                if total_optimizer_steps % args.checkpoint_interval == 0 and rank == 0:
                    save_checkpoint(args.output, student=student, teacher=teacher, loss=trainer.dino_loss,
                                    optimizer=optimizer, student_head=student_head, teacher_head=teacher_head,
                                    scaler=trainer.scaler,
                                    epoch=epoch, step=total_optimizer_steps,
                                    config={**experiment_config, "split": "source_train", "prompt_mode": "shared_and_hospital",
                                            "hospital_prompt_dropout": args.hospital_prompt_dropout,
                                            "epochs": args.epochs, "microstep": microstep,
                                            "world_size": world_size})
        if distributed and torch.distributed.is_initialized():
            torch.distributed.barrier()
        partial_accumulation = microsteps_per_epoch % args.accumulation_steps != 0
        trainer.flush()
        if partial_accumulation:
            total_optimizer_steps += 1
        if args.epochs > 0 and rank == 0:
            output_path = Path(args.output).expanduser()
            epoch_path = output_path.with_name(f"epoch_{epoch:03d}.pt")
            save_checkpoint(epoch_path, student=student, teacher=teacher, loss=trainer.dino_loss,
                            optimizer=optimizer, student_head=student_head, teacher_head=teacher_head,
                            scaler=trainer.scaler,
                            epoch=epoch, step=total_optimizer_steps,
                            config={**experiment_config, "split": "source_train", "prompt_mode": "shared_and_hospital",
                                    "hospital_prompt_dropout": args.hospital_prompt_dropout, "epochs": args.epochs,
                                    "microstep": microsteps_per_epoch, "world_size": world_size})
    if rank == 0:
        save_checkpoint(args.output, student=student, teacher=teacher, loss=trainer.dino_loss,
                        optimizer=optimizer, student_head=student_head, teacher_head=teacher_head,
                        scaler=trainer.scaler,
                        epoch=epochs, step=total_optimizer_steps,
                        config={**experiment_config, "split": "source_train", "prompt_mode": "shared_and_hospital",
                                "hospital_prompt_dropout": args.hospital_prompt_dropout, "epochs": args.epochs,
                                "steps": args.steps, "microstep": microsteps_per_epoch, "world_size": world_size})
        print(f"completed source-train SSL run: {epochs} epoch(s), {total_optimizer_steps} optimizer steps")
        print(f"checkpoint: {Path(args.output).expanduser()}")
    if distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
