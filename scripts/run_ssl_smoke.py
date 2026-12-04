"""Small source-train-only real-data DINO prompt adaptation smoke test."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.transforms.functional import pil_to_tensor

from histoprompt_lora.data.camelyon17 import Camelyon17Metadata
from histoprompt_lora.data.transforms import MultiCropConfig, make_multicrop_views
from histoprompt_lora.models.backbones import load_dinov3_vits16
from histoprompt_lora.models.prompts import DomainPromptBank, PromptedDINOv3
from histoprompt_lora.ssl import DINOHead, DINOLoss, DINOTrainer, save_checkpoint


MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


class SourceCropDataset(Dataset):
    def __init__(self, root: str | Path, *, limit: int, seed: int) -> None:
        records = list(Camelyon17Metadata(root).ssl_records())
        self.records = records if limit <= 0 else records[:limit]
        self.config = MultiCropConfig()
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        from PIL import Image
        with Image.open(record.image_path) as image:
            views = make_multicrop_views(image, record.sample_id, self.config, base_seed=self.seed)
        tensors = tuple((pil_to_tensor(view).float() / 255.0 - MEAN) / STD for view in views)
        # Tumor labels are intentionally not returned to the SSL caller.
        return {"views": tensors, "hospital_id": record.center, "sample_id": record.sample_id}


def collate(batch: list[dict[str, object]]) -> tuple[list[torch.Tensor], torch.Tensor]:
    views = [torch.stack([item["views"][view] for item in batch]) for view in range(8)]  # type: ignore[index]
    hospitals = torch.tensor([item["hospital_id"] for item in batch], dtype=torch.long)
    return views, hospitals


def main() -> None:
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--output", default="output/ssl_smoke/checkpoints/latest.pt")
    parser.add_argument("--resume", default="")
    args = parser.parse_args()
    if args.limit < 0 or args.steps <= 0 or args.epochs < 0 or args.batch_size <= 0 or args.workers < 0:
        raise ValueError("limit/workers must be nonnegative; steps/epochs/batch-size must be positive/nonnegative")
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
    dataset = SourceCropDataset(args.dataset_root, limit=args.limit, seed=42)
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, drop_last=True,
                        collate_fn=collate, num_workers=args.workers,
                        persistent_workers=args.workers > 0)
    backbone_student = load_dinov3_vits16(args.repo, args.checkpoint)
    backbone_teacher = load_dinov3_vits16(args.repo, args.checkpoint)
    prompt_student = DomainPromptBank(source_hospitals=(0, 3, 4))
    prompt_teacher = DomainPromptBank(source_hospitals=(0, 3, 4))
    prompt_teacher.load_state_dict(prompt_student.state_dict())
    student = PromptedDINOv3(backbone_student, prompt_student).to(device)
    teacher = PromptedDINOv3(backbone_teacher, prompt_teacher).to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    student_head = DINOHead().to(device)
    teacher_head = DINOHead().to(device)
    teacher_head.load_state_dict(student_head.state_dict())
    student_ddp = DistributedDataParallel(student, device_ids=[local_rank]) if distributed else student
    student_head_ddp = DistributedDataParallel(student_head, device_ids=[local_rank]) if distributed else student_head
    optimizer = torch.optim.AdamW(list(student.prompt_bank.parameters()) + list(student_head_ddp.parameters()), lr=1e-3)
    trainer = DINOTrainer(student_head=student_head_ddp, teacher_head=teacher_head,
                          dino_loss=DINOLoss(), optimizer=optimizer,
                          accumulation_steps=args.accumulation_steps,
                          student_prompt=student.prompt_bank, teacher_prompt=teacher.prompt_bank)
    teacher.eval(); student_ddp.train()
    # Frozen DINOv3 remains in evaluation mode; only prompt/head parameters train.
    student.backbone.eval()
    start_epoch = 0
    total_optimizer_steps = 0
    if args.resume:
        from histoprompt_lora.ssl import load_checkpoint
        state = load_checkpoint(args.resume, student=student, teacher=teacher, loss=trainer.dino_loss, optimizer=optimizer,
                                student_head=student_head, teacher_head=teacher_head)
        start_epoch = state["epoch"]
        total_optimizer_steps = state["step"]
        if args.epochs <= start_epoch:
            raise ValueError(f"resume checkpoint is at epoch {start_epoch}; --epochs must be greater")
    epochs = args.epochs if args.epochs > 0 else 1
    microsteps_per_epoch = (len(loader) if args.epochs > 0 else args.steps * args.accumulation_steps)
    for epoch in range(start_epoch + 1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        iterator = iter(loader)
        for microstep in range(1, microsteps_per_epoch + 1):
            try:
                views, hospitals = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                views, hospitals = next(iterator)
            views = [view.to(device, non_blocking=True) for view in views]
            hospitals = hospitals.to(device)
            with torch.no_grad():
                teacher_features = [teacher(views[index], hospitals, mode="shared_and_hospital")["x_norm_clstoken"] for index in range(2)]
            student_features = [student_ddp(view, hospitals, mode="shared_and_hospital")["x_norm_clstoken"] for view in views]
            loss = trainer.train_batch(student_features, teacher_features)
            if microstep % args.accumulation_steps == 0:
                total_optimizer_steps += 1
                if total_optimizer_steps % 10 == 0:
                    print(f"epoch: {epoch} step: {total_optimizer_steps} loss: {loss:.6f}")
        partial_accumulation = microsteps_per_epoch % args.accumulation_steps != 0
        trainer.flush()
        if partial_accumulation:
            total_optimizer_steps += 1
        if args.epochs > 0 and rank == 0:
            output_path = Path(args.output).expanduser()
            epoch_path = output_path.with_name(f"epoch_{epoch:03d}.pt")
            save_checkpoint(epoch_path, student=student, teacher=teacher, loss=trainer.dino_loss,
                            optimizer=optimizer, student_head=student_head, teacher_head=teacher_head,
                            epoch=epoch, step=total_optimizer_steps,
                            config={"split": "source_train", "prompt_mode": "shared_and_hospital", "epochs": args.epochs})
    if rank == 0:
        save_checkpoint(args.output, student=student, teacher=teacher, loss=trainer.dino_loss,
                        optimizer=optimizer, student_head=student_head, teacher_head=teacher_head,
                        epoch=epochs, step=total_optimizer_steps,
                        config={"split": "source_train", "prompt_mode": "shared_and_hospital", "epochs": args.epochs, "steps": args.steps, "world_size": world_size})
        print(f"completed source-train SSL run: {epochs} epoch(s), {total_optimizer_steps} optimizer steps")
        print(f"checkpoint: {Path(args.output).expanduser()}")
    if distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
