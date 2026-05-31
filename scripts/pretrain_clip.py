"""§3 — CLIP-style pretraining on EuroSAT.

You implement the training loop. This script provides the CLI scaffolding,
config loading, and logging hooks.

Usage:
    uv run python scripts/pretrain_clip.py --config configs/clip_eurosat.yaml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR

from basics.text_encoder import FrozenTextEncoder
from basics.vit import ViT
from vlm.clip import ProjectionHeads, clip_loss, init_logit_scale
from vlm.data import EUROSAT_CLASSES, build_eurosat_loaders
from vlm.eval import zeroshot_classification_accuracy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("runs/clip_eurosat"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--wandb", action="store_true", help="Log to W&B")
    p.add_argument("--pos-encoding", choices=["learned", "rope_1d", "rope_2d"], default=None)
    p.add_argument("--eval-img-size", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    train_cfg = cfg.get("train", {})
    vit_cfg = dict(cfg["vit"])
    if args.pos_encoding is not None:
        vit_cfg["pos_encoding"] = args.pos_encoding
        cfg["vit"]["pos_encoding"] = args.pos_encoding

    train_loader, val_loader, _ = build_eurosat_loaders(
        img_size=vit_cfg.get("img_size", 64),
        batch_size=train_cfg.get("batch_size", 256),
        num_workers=train_cfg.get("num_workers", 4),
    )
    eval_loader = val_loader
    if args.eval_img_size is not None and args.eval_img_size != vit_cfg.get("img_size", 64):
        _, eval_loader, _ = build_eurosat_loaders(
            img_size=args.eval_img_size,
            batch_size=train_cfg.get("batch_size", 256),
            num_workers=train_cfg.get("num_workers", 4),
        )

    vit = ViT(**vit_cfg).to(device)
    text_encoder = FrozenTextEncoder(
        cfg.get("text_encoder", {}).get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
    ).to(device)
    projection_heads = ProjectionHeads(
        d_image=vit.d_model,
        d_text=text_encoder.embedding_dim,
        d_proj=cfg.get("projection", {}).get("d_proj", 256),
    ).to(device)
    logit_scale = torch.nn.Parameter(init_logit_scale().detach().to(device))

    optim_cfg = cfg.get("optim", {})
    optimizer = torch.optim.AdamW(
        list(vit.parameters()) + list(projection_heads.parameters()) + [logit_scale],
        lr=optim_cfg.get("lr", 3e-4),
        betas=tuple(optim_cfg.get("betas", (0.9, 0.95))),
        weight_decay=optim_cfg.get("weight_decay", 0.1),
    )
    num_epochs = train_cfg.get("num_epochs", 20)
    total_steps = max(1, num_epochs * len(train_loader))
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    class_prompts = [f"a satellite image of {name}" for name in EUROSAT_CLASSES]
    prompt_to_idx = {prompt: i for i, prompt in enumerate(class_prompts)}
    with torch.no_grad():
        class_text_embeds = text_encoder(class_prompts).to(device)

    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(project="clip-eurosat", config=cfg)

    best_val_acc = -1.0
    global_step = 0
    log_every = train_cfg.get("log_every", 50)
    eval_every_epoch = train_cfg.get("eval_every_epoch", 1)
    metrics_history = []

    for epoch in range(1, num_epochs + 1):
        vit.train()
        projection_heads.train()
        running_loss = 0.0

        for step, (images, captions) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            caption_indices = torch.tensor(
                [prompt_to_idx[caption] for caption in captions],
                device=device,
                dtype=torch.long,
            )
            text_embeds = class_text_embeds[caption_indices]

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                image_embeds = vit(images)
                image_proj, text_proj = projection_heads(image_embeds, text_embeds)
                loss = clip_loss(image_proj, text_proj, logit_scale)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            logit_scale.data.clamp_(max=math.log(100.0))

            global_step += 1
            running_loss += loss.item()
            if step % log_every == 0:
                avg_loss = running_loss / log_every
                running_loss = 0.0
                lr = scheduler.get_last_lr()[0]
                print(
                    f"epoch {epoch}/{num_epochs} step {step}/{len(train_loader)} "
                    f"loss {avg_loss:.4f} lr {lr:.2e} logit_scale {logit_scale.item():.3f}"
                )
                if wandb_run is not None:
                    wandb.log(
                        {
                            "train/loss": avg_loss,
                            "train/lr": lr,
                            "train/logit_scale": logit_scale.item(),
                            "step": global_step,
                            "epoch": epoch,
                        }
                    )

        if epoch % eval_every_epoch == 0:
            val_acc = zeroshot_classification_accuracy(
                vit=vit,
                projection_heads=projection_heads,
                text_encoder=text_encoder,
                val_loader=val_loader,
                class_prompts=class_prompts,
                class_indices=list(range(len(class_prompts))),
                device=device,
            )
            print(f"epoch {epoch}/{num_epochs} val_acc {val_acc:.4f}")
            metrics = {"epoch": epoch, "val_acc": val_acc}
            if eval_loader is not val_loader:
                extrap_acc = zeroshot_classification_accuracy(
                    vit=vit,
                    projection_heads=projection_heads,
                    text_encoder=text_encoder,
                    val_loader=eval_loader,
                    class_prompts=class_prompts,
                    class_indices=list(range(len(class_prompts))),
                    device=device,
                )
                print(
                    f"epoch {epoch}/{num_epochs} "
                    f"eval_img_size {args.eval_img_size} val_acc {extrap_acc:.4f}"
                )
                metrics["extrap_img_size"] = args.eval_img_size
                metrics["extrap_val_acc"] = extrap_acc
            metrics_history.append(metrics)
            if wandb_run is not None:
                wandb.log({"val/accuracy": val_acc, "epoch": epoch, "step": global_step})

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(
                    {
                        "vit": vit.state_dict(),
                        "projection_heads": projection_heads.state_dict(),
                        "logit_scale": logit_scale.detach().cpu(),
                        "cfg": cfg,
                        "epoch": epoch,
                        "val_acc": val_acc,
                    },
                    args.output_dir / "best.pt",
                )

    with open(args.output_dir / "metrics.json", "w") as f:
        json.dump(
            {
                "pos_encoding": vit_cfg.get("pos_encoding", "learned"),
                "best_val_acc": best_val_acc,
                "history": metrics_history,
            },
            f,
            indent=2,
        )

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
