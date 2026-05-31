"""§5 — VLM training on CLEVR.

Usage:
    uv run python scripts/train_vlm.py --config configs/vlm_clevr.yaml \\
        --injection all_patches --mask-mode image_bidir \\
        --freeze-config A
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import torch
import yaml
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModelForCausalLM, AutoTokenizer

from basics.lora import LoRALinear
from basics.vit import ViT
from vlm.data import build_clevr_loaders
from vlm.eval import batch_clevr_accuracy
from vlm.model import VisionLanguageModel
from vlm.projector import VisionLanguageProjector


def _num_visual_tokens(vit: ViT, injection: str) -> int:
    if injection == "cls":
        return 1
    return vit.patch_embed.num_patches + 1


def _set_trainable(module: torch.nn.Module, trainable: bool) -> None:
    for param in module.parameters():
        param.requires_grad = trainable


def _apply_lora_to_decoder(decoder: torch.nn.Module, rank: int = 8, alpha: float = 16.0) -> None:
    for module in decoder.modules():
        if hasattr(module, "q_proj") and isinstance(module.q_proj, torch.nn.Linear):
            module.q_proj = LoRALinear(module.q_proj, rank, alpha)
        if hasattr(module, "v_proj") and isinstance(module.v_proj, torch.nn.Linear):
            module.v_proj = LoRALinear(module.v_proj, rank, alpha)


def _make_text_batch(batch: dict, tokenizer, device: torch.device, injection: str) -> dict:
    prompts = []
    full_texts = []
    for question, answer in zip(batch["question"], batch["answer"]):
        image_prefix = "<image>\n" if injection == "interleaved" else ""
        prompt = f"{image_prefix}Question: {question}\nAnswer:"
        full_text = f"{prompt} {answer}"
        prompts.append(prompt)
        full_texts.append(full_text)

    tokenized = tokenizer(
        full_texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    labels = tokenized["input_ids"].clone()
    labels[tokenized["attention_mask"] == 0] = -100

    prompt_tokenized = tokenizer(
        prompts,
        padding=False,
        truncation=True,
        add_special_tokens=True,
    )
    for i, prompt_ids in enumerate(prompt_tokenized["input_ids"]):
        labels[i, : len(prompt_ids)] = -100

    return {
        "input_ids": tokenized["input_ids"].to(device),
        "attention_mask": tokenized["attention_mask"].to(device),
        "labels": labels.to(device),
    }


def _extract_answer(text: str) -> str:
    text = text.strip()
    if "Answer:" in text:
        text = text.split("Answer:", 1)[1].strip()
    lines = text.splitlines()
    if not lines:
        return ""
    text = lines[0].strip()
    return text.rstrip(".!?,;:")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--pretrained-vit", type=Path, required=True,
                   help="Path to CLIP-pretrained ViT checkpoint from §3")
    p.add_argument(
        "--injection",
        choices=["cls", "all_patches", "interleaved"],
        default="all_patches",
    )
    p.add_argument(
        "--mask-mode",
        choices=["causal", "image_bidir"],
        default="causal",
    )
    p.add_argument(
        "--freeze-config",
        choices=["A", "B", "C", "D"],
        default="A",
        help="Per writeup §5.6: A=projector only, B=+decoder LoRA, "
             "C=+full decoder, D=all three.",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--eval-every-steps", type=int, default=None)
    p.add_argument("--position-mode", choices=["naive", "mrope"], default="naive")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.output_dir is None:
        args.output_dir = (
            Path("runs") / f"vlm_{args.injection}_{args.mask_mode}_{args.freeze_config}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    train_cfg = cfg.get("train", {})
    decoder_cfg = cfg["decoder"]

    vit_ckpt = torch.load(args.pretrained_vit, map_location=device)
    vit_cfg = vit_ckpt["cfg"]["vit"]
    train_loader, val_loader = build_clevr_loaders(
        img_size=vit_cfg.get("img_size", 64),
        batch_size=train_cfg.get("batch_size", 32),
        num_workers=train_cfg.get("num_workers", 4),
    )

    tokenizer = AutoTokenizer.from_pretrained(decoder_cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    image_token_id = None
    if args.injection == "interleaved":
        tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
        image_token_id = tokenizer.convert_tokens_to_ids("<image>")

    dtype = torch.bfloat16 if decoder_cfg.get("torch_dtype") == "bfloat16" else torch.float32
    decoder_kwargs = {
        "torch_dtype": dtype,
    }
    if device.type == "cuda":
        attn_implementation = decoder_cfg.get("attn_implementation", "flash_attention_2")
        if (
            attn_implementation == "flash_attention_2"
            and importlib.util.find_spec("flash_attn") is None
        ):
            print("flash-attn is not installed; falling back to attn_implementation='sdpa'.")
            attn_implementation = "sdpa"
        decoder_kwargs["attn_implementation"] = attn_implementation
    decoder = AutoModelForCausalLM.from_pretrained(
        decoder_cfg["model_name"],
        **decoder_kwargs,
    ).to(device)
    if args.injection == "interleaved":
        decoder.resize_token_embeddings(len(tokenizer))

    vit = ViT(**vit_cfg).to(device)
    vit.load_state_dict(vit_ckpt["vit"])
    projector = VisionLanguageProjector(
        d_image=vit.d_model,
        d_decoder=decoder.get_input_embeddings().embedding_dim,
        expansion=cfg.get("projector", {}).get("expansion", 4),
    ).to(device)

    _set_trainable(vit, False)
    _set_trainable(decoder, False)
    _set_trainable(projector, True)

    if args.freeze_config == "B":
        _apply_lora_to_decoder(decoder)
    elif args.freeze_config == "C":
        _set_trainable(decoder, True)
    elif args.freeze_config == "D":
        _set_trainable(vit, True)
        _set_trainable(decoder, True)

    model = VisionLanguageModel(
        vit=vit,
        projector=projector,
        decoder=decoder,
        tokenizer=tokenizer,
        image_token_id=image_token_id,
    ).to(device)

    optim_cfg = cfg.get("optim", {})
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=optim_cfg.get("lr", 1e-4),
        betas=tuple(optim_cfg.get("betas", (0.9, 0.95))),
        weight_decay=optim_cfg.get("weight_decay", 0.0),
    )

    num_steps = args.num_steps or train_cfg.get("num_steps", 2000)
    grad_accum = train_cfg.get("gradient_accumulation_steps", 4)
    warmup_steps = min(optim_cfg.get("warmup_steps", 50), num_steps)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, num_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val = -1.0
    global_step = 0
    running_loss = 0.0
    train_iter = iter(train_loader)
    start_time = time.perf_counter()
    last_scores = None

    while global_step < num_steps:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            images = batch["image"].to(device, non_blocking=True)
            text = _make_text_batch(batch, tokenizer, device, args.injection)
            out = model(
                images=images,
                input_ids=text["input_ids"],
                attention_mask=text["attention_mask"],
                labels=text["labels"],
                injection=args.injection,
                mask_mode=args.mask_mode,
                position_mode=args.position_mode,
            )
            loss = out["loss"] / grad_accum
            loss.backward()
            running_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        global_step += 1

        if global_step % train_cfg.get("log_every", 25) == 0:
            avg_loss = running_loss / train_cfg.get("log_every", 25)
            running_loss = 0.0
            peak_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2)
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"step {global_step}/{num_steps} loss {avg_loss:.4f} "
                f"lr {scheduler.get_last_lr()[0]:.2e} grad_norm {float(grad_norm):.3f} "
                f"peak_mem_mb {peak_mb:.1f}"
            )

        eval_every_steps = args.eval_every_steps or train_cfg.get("eval_every_steps", 200)
        if global_step % eval_every_steps == 0:
            model.eval()
            predictions = []
            golds = []
            q_types = []
            max_eval = train_cfg.get("eval_max_examples", 500)
            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(device, non_blocking=True)
                    prompts = [
                        ("<image>\n" if args.injection == "interleaved" else "")
                        + f"Question: {q}\nAnswer:"
                        for q in batch["question"]
                    ]
                    preds = model.generate(
                        images,
                        prompts,
                        injection=args.injection,
                        position_mode=args.position_mode,
                        max_new_tokens=cfg.get("generation", {}).get("max_new_tokens", 32),
                        do_sample=cfg.get("generation", {}).get("do_sample", False),
                        temperature=cfg.get("generation", {}).get("temperature", 1.0),
                        top_p=cfg.get("generation", {}).get("top_p", 1.0),
                    )
                    preds = [_extract_answer(pred) for pred in preds]
                    predictions.extend(preds)
                    golds.extend(batch["answer"])
                    q_types.extend(batch["q_type"])
                    if len(golds) >= max_eval:
                        break
            scores = batch_clevr_accuracy(
                predictions[:max_eval], golds[:max_eval], q_types[:max_eval]
            )
            print(f"step {global_step} val {json.dumps(scores)}")
            if scores["overall"] > best_val:
                best_val = scores["overall"]
                last_scores = scores
                torch.save(
                    {
                        "model": model.state_dict(),
                        "cfg": cfg,
                        "vit_cfg": vit_cfg,
                        "injection": args.injection,
                        "mask_mode": args.mask_mode,
                        "position_mode": args.position_mode,
                        "freeze_config": args.freeze_config,
                        "image_token_id": image_token_id,
                        "best_val": best_val,
                        "step": global_step,
                    },
                    args.output_dir / "best.pt",
                )

    wall_clock_seconds = time.perf_counter() - start_time
    peak_memory_bytes = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )
    metrics = {
        "injection": args.injection,
        "mask_mode": args.mask_mode,
        "position_mode": args.position_mode,
        "freeze_config": args.freeze_config,
        "best_val": best_val,
        "last_val": last_scores,
        "num_steps": global_step,
        "visual_tokens": _num_visual_tokens(vit, args.injection),
        "peak_memory_bytes": int(peak_memory_bytes),
        "peak_memory_mb": float(peak_memory_bytes / (1024**2)),
        "wall_clock_seconds": wall_clock_seconds,
        "seconds_per_step": wall_clock_seconds / max(global_step, 1),
    }

    with open(args.output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
