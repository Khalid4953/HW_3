"""Vision-Language Model — §5.

You implement: VisionLanguageModel.

Three injection strategies to support:
  - "cls":          Single visual token (the ViT's CLS embedding) prepended.
  - "all_patches":  All N+1 visual tokens (CLS + patches) prepended.
  - "interleaved":  A special <image> token in the prompt is replaced by the
                    sequence of patch embeddings at runtime.

Two attention masking strategies to support (Problem `masking`):
  - "causal":         Fully causal across the whole sequence.
  - "image_bidir":    Bidirectional within the image block, causal everywhere
                      else. Use vlm.masking.build_image_bidir_mask().
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

InjectionMode = Literal["cls", "all_patches", "interleaved"]
MaskMode = Literal["causal", "image_bidir"]
PositionMode = Literal["naive", "mrope"]


def _build_image_bidir_mask_at_positions(
    attention_mask: torch.Tensor,
    visual_starts: torch.Tensor,
    n_visual: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    B, T = attention_mask.shape
    device = attention_mask.device
    min_value = torch.finfo(dtype).min
    mask = torch.triu(
        torch.full((T, T), min_value, device=device, dtype=dtype),
        diagonal=1,
    )
    mask = mask.unsqueeze(0).expand(B, -1, -1).clone()

    for i, start in enumerate(visual_starts.tolist()):
        end = start + n_visual
        mask[i, start:end, start:end] = 0

    pad_mask = (attention_mask == 0)[:, None, :].expand(B, T, T)
    mask = mask.masked_fill(pad_mask, min_value)
    return mask.unsqueeze(1)


def _build_mrope_position_ids(
    attention_mask: torch.Tensor,
    visual_starts: torch.Tensor,
    n_visual: int,
) -> torch.Tensor:
    B, T = attention_mask.shape
    device = attention_mask.device
    position_ids = torch.zeros((B, T), device=device, dtype=torch.long)

    for i, start_tensor in enumerate(visual_starts):
        start = int(start_tensor.item())
        valid_len = int(attention_mask[i].sum().item())

        if start > 0:
            position_ids[i, :start] = torch.arange(start, device=device)

        if n_visual == 1:
            visual_positions = torch.tensor([start], device=device, dtype=torch.long)
            text_offset = start + 1
        else:
            grid = int((n_visual - 1) ** 0.5)
            y_coords, x_coords = torch.meshgrid(
                torch.arange(grid, device=device),
                torch.arange(grid, device=device),
                indexing="ij",
            )
            patch_positions = torch.maximum(x_coords.flatten(), y_coords.flatten()) + start + 1
            visual_positions = torch.cat(
                [torch.tensor([start], device=device, dtype=torch.long), patch_positions]
            )
            text_offset = start + grid + 1

        end = start + n_visual
        position_ids[i, start:end] = visual_positions[:n_visual]
        if end < valid_len:
            position_ids[i, end:valid_len] = torch.arange(
                text_offset,
                text_offset + (valid_len - end),
                device=device,
            )

    return position_ids


class VisionLanguageModel(nn.Module):
    """ViT image encoder + projector + pretrained causal LM decoder.

    Args:
        vit:       Your CLIP-pretrained ViT from §3.
        projector: vlm.projector.VisionLanguageProjector instance.
        decoder:   HuggingFace causal LM (e.g., SmolLM2-360M-Instruct) loaded
                   in bf16 with FlashAttention-2.
        tokenizer: Matching HF tokenizer.
        image_token_id: Token ID corresponding to the special <image> placeholder
                        in interleaved mode (None for cls / all_patches modes).

    Forward:
        images:         (B, 3, H, W) float tensor.
        input_ids:      (B, T) tokenized text.
        attention_mask: (B, T) text attention mask from the tokenizer.
        labels:         (B, T) for loss computation, or None for inference.
                        Visual-token positions must be set to -100 in labels
                        before being passed in (so they're masked out by HF's
                        loss).
        injection:      One of "cls", "all_patches", "interleaved".
        mask_mode:      One of "causal", "image_bidir".
        position_mode:  "naive" uses ordinary sequential decoder positions;
                        "mrope" assigns image-token positions from the visual grid.

    Returns:
        A dict with at least:
          - "loss":   scalar (only if labels was provided).
          - "logits": (B, T_total, vocab_size).
    """

    def __init__(
        self,
        vit: nn.Module,
        projector: nn.Module,
        decoder: nn.Module,
        tokenizer,
        image_token_id: int | None = None,
    ) -> None:
        super().__init__()
        self.vit = vit
        self.projector = projector
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.image_token_id = image_token_id

    def _decoder_embeddings(self) -> nn.Module:
        return self.decoder.get_input_embeddings()

    def _encode_visual(self, images: torch.Tensor, injection: InjectionMode) -> torch.Tensor:
        if injection == "cls":
            image_features = self.vit(images)
        else:
            image_features = self.vit(images, return_all_tokens=True)
        return self.projector(image_features)

    def _stitch_inputs(
        self,
        visual_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None,
        injection: InjectionMode,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, torch.Tensor]:
        text_embeds = self._decoder_embeddings()(input_ids)
        visual_embeds = visual_embeds.to(dtype=text_embeds.dtype)
        B, n_visual, _ = visual_embeds.shape

        if injection in ("cls", "all_patches"):
            inputs_embeds = torch.cat([visual_embeds, text_embeds], dim=1)
            visual_mask = torch.ones(
                B, n_visual, device=attention_mask.device, dtype=attention_mask.dtype
            )
            stitched_attention = torch.cat([visual_mask, attention_mask], dim=1)
            if labels is None:
                stitched_labels = None
            else:
                ignore = torch.full(
                    (B, n_visual), -100, device=labels.device, dtype=labels.dtype
                )
                stitched_labels = torch.cat([ignore, labels], dim=1)
            visual_starts = torch.zeros(B, device=input_ids.device, dtype=torch.long)
            return inputs_embeds, stitched_attention, stitched_labels, n_visual, visual_starts

        if self.image_token_id is None:
            raise ValueError("interleaved injection requires image_token_id")

        stitched_embeds = []
        stitched_masks = []
        stitched_labels_list = []
        visual_starts = []
        image_token_counts = (input_ids == self.image_token_id).sum(dim=1)
        if not torch.all(image_token_counts == 1):
            raise ValueError("each example must contain exactly one <image> token")

        for i in range(B):
            image_pos = torch.nonzero(input_ids[i] == self.image_token_id, as_tuple=False)[0, 0]
            visual_starts.append(image_pos)
            stitched_embeds.append(
                torch.cat(
                    [
                        text_embeds[i, :image_pos],
                        visual_embeds[i],
                        text_embeds[i, image_pos + 1 :],
                    ],
                    dim=0,
                )
            )
            stitched_masks.append(
                torch.cat(
                    [
                        attention_mask[i, :image_pos],
                        torch.ones(n_visual, device=attention_mask.device, dtype=attention_mask.dtype),
                        attention_mask[i, image_pos + 1 :],
                    ],
                    dim=0,
                )
            )
            if labels is not None:
                stitched_labels_list.append(
                    torch.cat(
                        [
                            labels[i, :image_pos],
                            torch.full(
                                (n_visual,), -100, device=labels.device, dtype=labels.dtype
                            ),
                            labels[i, image_pos + 1 :],
                        ],
                        dim=0,
                    )
                )

        stitched_labels = torch.stack(stitched_labels_list) if labels is not None else None
        return (
            torch.stack(stitched_embeds),
            torch.stack(stitched_masks),
            stitched_labels,
            n_visual,
            torch.stack(visual_starts).to(device=input_ids.device, dtype=torch.long),
        )

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        injection: InjectionMode = "cls",
        mask_mode: MaskMode = "causal",
        position_mode: PositionMode = "naive",
    ) -> dict:
        visual_embeds = self._encode_visual(images, injection)
        (
            inputs_embeds,
            stitched_attention,
            stitched_labels,
            n_visual,
            visual_starts,
        ) = self._stitch_inputs(
            visual_embeds, input_ids, attention_mask, labels, injection
        )

        decoder_attention = stitched_attention
        if mask_mode == "image_bidir":
            decoder_attention = _build_image_bidir_mask_at_positions(
                attention_mask=stitched_attention,
                visual_starts=visual_starts,
                n_visual=n_visual,
                dtype=inputs_embeds.dtype,
            )
        position_ids = None
        if position_mode == "mrope":
            position_ids = _build_mrope_position_ids(
                attention_mask=stitched_attention,
                visual_starts=visual_starts,
                n_visual=n_visual,
            )

        out = self.decoder(
            inputs_embeds=inputs_embeds,
            attention_mask=decoder_attention,
            position_ids=position_ids,
            labels=stitched_labels,
            use_cache=False,
        )
        return {"loss": out.loss, "logits": out.logits}

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        prompts: list[str],
        injection: InjectionMode = "cls",
        position_mode: PositionMode = "naive",
        max_new_tokens: int = 32,
        **gen_kwargs,
    ) -> list[str]:
        """Generate text continuations conditioned on images + prompts.

        Useful for §5's qualitative evaluation problem (vlm_qualitative).
        """
        device = images.device
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        visual_embeds = self._encode_visual(images, injection)
        inputs_embeds, stitched_attention, _, n_visual, visual_starts = self._stitch_inputs(
            visual_embeds, input_ids, attention_mask, None, injection
        )
        position_ids = None
        if position_mode == "mrope":
            position_ids = _build_mrope_position_ids(
                attention_mask=stitched_attention,
                visual_starts=visual_starts,
                n_visual=n_visual,
            )
        gen_ids = self.decoder.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=stitched_attention,
            position_ids=position_ids,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            **gen_kwargs,
        )
        return self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
