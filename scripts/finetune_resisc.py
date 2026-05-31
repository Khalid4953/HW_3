"""§4 — Compare full FT, LoRA, and linear probe on RESISC45.

Usage:
    uv run python scripts/finetune_resisc.py --config configs/lora_resisc.yaml \\
        --method lora --rank 8 --pretrained runs/clip_eurosat/best.pt
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.optim.lr_scheduler import LambdaLR

from basics.lora import apply_lora_to_attention
from basics.vit import ViT
from vlm.data import build_resisc45_loaders


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--method", choices=["linear_probe", "lora", "full_ft"], required=True)
    p.add_argument("--rank", type=int, default=8, help="LoRA rank (only for --method lora)")
    p.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha (only for --method lora)")
    p.add_argument("--pretrained", type=Path, required=True,
                   help="Path to CLIP-pretrained ViT checkpoint from §3")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.output_dir is None:
        args.output_dir = Path("runs") / f"resisc_{args.method}_rank{args.rank}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    ckpt = torch.load(args.pretrained, map_location=device)
    vit_cfg = ckpt["cfg"]["vit"]
    train_cfg = cfg.get("train", {})
    optim_cfg = cfg.get("optim", {})

    train_loader, test_loader = build_resisc45_loaders(
        img_size=vit_cfg.get("img_size", 64),
        batch_size=train_cfg.get("batch_size", 128),
        num_workers=train_cfg.get("num_workers", 4),
    )

    vit = ViT(**vit_cfg).to(device)
    vit.load_state_dict(ckpt["vit"])

    if args.method == "linear_probe":
        for param in vit.parameters():
            param.requires_grad = False
    elif args.method == "lora":
        vit = apply_lora_to_attention(vit, args.rank, args.alpha)
    elif args.method == "full_ft":
        for param in vit.parameters():
            param.requires_grad = True

    model = nn.Sequential(vit, nn.Linear(vit.d_model, cfg.get("num_classes", 45))).to(device)
    criterion = nn.CrossEntropyLoss()

    lr = cfg.get("methods", {}).get(args.method, {}).get("lr", optim_cfg.get("lr", 1e-4))
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=lr,
        betas=tuple(optim_cfg.get("betas", (0.9, 0.999))),
        weight_decay=optim_cfg.get("weight_decay", 0.01),
    )

    num_epochs = train_cfg.get("num_epochs", 10)
    total_steps = max(1, num_epochs * len(train_loader))
    warmup_steps = min(optim_cfg.get("warmup_steps", 100), total_steps)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    log_every = train_cfg.get("log_every", 25)

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        for step, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            if step % log_every == 0:
                avg_loss = running_loss / log_every
                running_loss = 0.0
                print(
                    f"epoch {epoch}/{num_epochs} step {step}/{len(train_loader)} "
                    f"loss {avg_loss:.4f} lr {scheduler.get_last_lr()[0]:.2e}"
                )

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            preds = model(images).argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.numel()

    wall_clock_seconds = time.perf_counter() - start_time
    peak_memory_bytes = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(
        param.numel() for param in model.parameters() if param.requires_grad
    )

    metrics = {
        "method": args.method,
        "rank": args.rank if args.method == "lora" else None,
        "alpha": args.alpha if args.method == "lora" else None,
        "test_accuracy": correct / max(total, 1),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_ratio": trainable_params / total_params,
        "peak_memory_bytes": int(peak_memory_bytes),
        "peak_memory_mb": float(peak_memory_bytes / (1024**2)),
        "wall_clock_seconds": wall_clock_seconds,
        "num_epochs": num_epochs,
        "lr": lr,
    }

    with open(args.output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    torch.save(model.state_dict(), args.output_dir / "last.pt")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
