"""§5 — Qualitative evaluation of a trained VLM.

Generates predictions on a held-out CLEVR sample and reports per-q_type
accuracy. Useful for both Problem (vlm_qualitative) and Problem (mrope_impl).

Usage:
    uv run python scripts/eval_vlm.py \\
        --checkpoint runs/vlm_all_patches_image_bidir_A/best.pt \\
        --num-examples 10 --save-images
"""

from __future__ import annotations

import argparse
import json
import importlib.util
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image
from transformers import AutoModelForCausalLM, AutoTokenizer

from basics.lora import LoRALinear
from basics.vit import ViT
from vlm.data import CLEVRMiniDataset, IMAGENET_MEAN, IMAGENET_STD
from vlm.eval import batch_clevr_accuracy, clevr_exact_match
from vlm.model import VisionLanguageModel
from vlm.projector import VisionLanguageProjector


def _apply_lora_to_decoder(decoder: torch.nn.Module, rank: int = 8, alpha: float = 16.0) -> None:
    for module in decoder.modules():
        if hasattr(module, "q_proj") and isinstance(module.q_proj, torch.nn.Linear):
            module.q_proj = LoRALinear(module.q_proj, rank, alpha)
        if hasattr(module, "v_proj") and isinstance(module.v_proj, torch.nn.Linear):
            module.v_proj = LoRALinear(module.v_proj, rank, alpha)


def _extract_answer(text: str) -> str:
    text = text.strip()
    if "Answer:" in text:
        text = text.split("Answer:", 1)[1].strip()
    lines = text.splitlines()
    if not lines:
        return ""
    return lines[0].strip().rstrip(".!?,;:")


def _collate(batch):
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "question": [b["question"] for b in batch],
        "answer": [b["answer"] for b in batch],
        "q_type": [b["q_type"] for b in batch],
    }


def _unnormalize(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--num-examples", type=int, default=10,
                   help="Number of examples to dump for qualitative inspection")
    p.add_argument("--max-eval", type=int, default=500,
                   help="Number of examples to use for accuracy computation")
    p.add_argument("--save-images", action="store_true",
                   help="Save the example images alongside the JSON output")
    p.add_argument("--output-dir", type=Path, default=Path("runs/vlm_qualitative"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["cfg"]
    vit_cfg = ckpt["vit_cfg"]
    injection = ckpt["injection"]
    position_mode = ckpt.get("position_mode", "naive")
    freeze_config = ckpt.get("freeze_config", "A")
    decoder_cfg = cfg["decoder"]

    tokenizer = AutoTokenizer.from_pretrained(decoder_cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    image_token_id = None
    if injection == "interleaved":
        tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
        image_token_id = tokenizer.convert_tokens_to_ids("<image>")

    dtype = torch.bfloat16 if decoder_cfg.get("torch_dtype") == "bfloat16" else torch.float32
    decoder_kwargs = {"torch_dtype": dtype}
    if device.type == "cuda":
        attn_implementation = decoder_cfg.get("attn_implementation", "flash_attention_2")
        if (
            attn_implementation == "flash_attention_2"
            and importlib.util.find_spec("flash_attn") is None
        ):
            attn_implementation = "sdpa"
        decoder_kwargs["attn_implementation"] = attn_implementation

    decoder = AutoModelForCausalLM.from_pretrained(
        decoder_cfg["model_name"], **decoder_kwargs
    ).to(device)
    if injection == "interleaved":
        decoder.resize_token_embeddings(len(tokenizer))
    if freeze_config == "B":
        _apply_lora_to_decoder(decoder)

    vit = ViT(**vit_cfg).to(device)
    projector = VisionLanguageProjector(
        d_image=vit.d_model,
        d_decoder=decoder.get_input_embeddings().embedding_dim,
        expansion=cfg.get("projector", {}).get("expansion", 4),
    ).to(device)

    model = VisionLanguageModel(
        vit=vit,
        projector=projector,
        decoder=decoder,
        tokenizer=tokenizer,
        image_token_id=image_token_id,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = CLEVRMiniDataset(args.split, img_size=vit_cfg.get("img_size", 64))
    eval_ds = Subset(ds, range(min(args.max_eval, len(ds))))
    loader = DataLoader(eval_ds, batch_size=32, shuffle=False, collate_fn=_collate)

    predictions = []
    golds = []
    q_types = []
    rows = []
    saved = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            prompts = [
                ("<image>\n" if injection == "interleaved" else "")
                + f"Question: {q}\nAnswer:"
                for q in batch["question"]
            ]
            preds = model.generate(
                images,
                prompts,
                injection=injection,
                position_mode=position_mode,
                max_new_tokens=cfg.get("generation", {}).get("max_new_tokens", 32),
                do_sample=False,
            )
            preds = [_extract_answer(pred) for pred in preds]
            predictions.extend(preds)
            golds.extend(batch["answer"])
            q_types.extend(batch["q_type"])

            for i, (question, gold, pred, q_type) in enumerate(
                zip(batch["question"], batch["answer"], preds, batch["q_type"])
            ):
                image_file = None
                if saved < args.num_examples:
                    if args.save_images:
                        image_file = f"example_{saved:03d}.png"
                        save_image(
                            _unnormalize(images[i : i + 1]).cpu(),
                            args.output_dir / image_file,
                        )
                    rows.append(
                        {
                            "image_file": image_file,
                            "question": question,
                            "gold": gold,
                            "prediction": pred,
                            "q_type": q_type,
                            "correct": clevr_exact_match(pred, gold),
                        }
                    )
                    saved += 1

    scores = batch_clevr_accuracy(predictions, golds, q_types)
    with open(args.output_dir / "examples.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with open(args.output_dir / "metrics.json", "w") as f:
        json.dump(scores, f, indent=2)

    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
