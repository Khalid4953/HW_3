"""Vision Transformer — §2.

You implement: PatchEmbeddings, ViT.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from basics.model import Block, MLP
from basics.rope import RoPE1D, RoPE2D


class PatchEmbeddings(nn.Module):
    """Split an image into non-overlapping patches and project each to d_model.

    Implemented with a strided Conv2d whose kernel size and stride both equal
    `patch_size`.

    Args:
        img_size:   Input image side length (assumed square). Must be divisible
                    by patch_size.
        patch_size: Side length of each patch in pixels.
        d_model:    Output embedding dimension per patch.

    Forward:
        x: (B, 3, img_size, img_size) float tensor.
        returns: (B, num_patches, d_model) where num_patches = (img_size // patch_size) ** 2.
    """

    def __init__(self, img_size: int, patch_size: int, d_model: int) -> None:
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
            
        # TODO: implement.
        # Hint: use nn.Conv2d with kernel_size=patch_size, stride=patch_size,
        # in_channels=3, out_channels=d_model. Then flatten the spatial dims
        # and transpose so each patch is a token.
        self.proj = nn.Conv2d(kernel_size = patch_size, stride = patch_size, in_channels = 3, out_channels=d_model)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1,2)


class RoPEHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        head_dim: int,
        block_size: int,
        pos_encoding: str,
        dropout: float = 0.0,
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.pos_encoding = pos_encoding
        self.q_proj = nn.Linear(d_model, head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, head_dim, bias=False)
        self.rope1d = (
            RoPE1D(head_dim, max_seq_len=block_size, base=rope_base)
            if pos_encoding == "rope_1d"
            else None
        )
        self.rope2d = (
            RoPE2D(
                head_dim,
                grid_size=max(1, int((block_size - 1) ** 0.5)),
                base=rope_base,
            )
            if pos_encoding == "rope_2d"
            else None
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        if self.rope1d is not None:
            assert isinstance(positions, torch.Tensor)
            q = self.rope1d(q.unsqueeze(1), positions).squeeze(1)
            k = self.rope1d(k.unsqueeze(1), positions).squeeze(1)
        elif self.rope2d is not None:
            assert isinstance(positions, tuple)
            q = self.rope2d(q.unsqueeze(1), positions[0], positions[1]).squeeze(1)
            k = self.rope2d(k.unsqueeze(1), positions[0], positions[1]).squeeze(1)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        return attn @ v


class RoPEMultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        block_size: int,
        pos_encoding: str,
        dropout: float = 0.0,
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        head_dim = d_model // num_heads
        self.heads = nn.ModuleList(
            [
                RoPEHead(
                    d_model=d_model,
                    head_dim=head_dim,
                    block_size=block_size,
                    pos_encoding=pos_encoding,
                    dropout=dropout,
                    rope_base=rope_base,
                )
                for _ in range(num_heads)
            ]
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        out = torch.cat([head(x, positions) for head in self.heads], dim=-1)
        return self.dropout(self.out_proj(out))


class RoPEBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        block_size: int,
        pos_encoding: str,
        dropout: float = 0.0,
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = RoPEMultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            block_size=block_size,
            pos_encoding=pos_encoding,
            dropout=dropout,
            rope_base=rope_base,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model=d_model, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), positions)
        x = x + self.mlp(self.ln2(x))
        return x



class ViT(nn.Module):
    """Vision Transformer.

    Pipeline:
      1. Patchify with `PatchEmbeddings`.
      2. Prepend a learnable [CLS] token.
      3. Add a learnable positional embedding of shape (1, num_patches+1, d_model).
      4. Pass the sequence through `num_blocks` Transformer Blocks
         (with is_decoder=False).
      5. Apply a final LayerNorm.
      6. Return only the [CLS] slice — shape (B, d_model).

    For §5 (VLM), you may want a `return_all_tokens=True` flag that returns the
    full (B, num_patches+1, d_model) sequence instead. Add it when you get there.

    Args:
        img_size, patch_size, d_model, num_heads, num_blocks, dropout
    """

    def __init__(
        self,
        img_size: int,
        patch_size: int,
        d_model: int,
        num_heads: int,
        num_blocks: int,
        dropout: float = 0.1,
        pos_encoding: str = "learned",
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__()
        assert pos_encoding in {"learned", "rope_1d", "rope_2d"}
        self.d_model = d_model
        self.pos_encoding = pos_encoding
        self.patch_embed = PatchEmbeddings(img_size, patch_size, d_model)
        self.num_patches = self.patch_embed.num_patches
        block_size = self.num_patches + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = (
            nn.Parameter(torch.zeros(1, block_size, d_model))
            if pos_encoding == "learned"
            else None
        )
        self.blocks = nn.ModuleList(
            [
                (
                    Block(
                        d_model=d_model,
                        num_heads=num_heads,
                        block_size=block_size,
                        is_decoder=False,
                        dropout=dropout,
                    )
                    if pos_encoding == "learned"
                    else RoPEBlock(
                        d_model=d_model,
                        num_heads=num_heads,
                        block_size=block_size,
                        pos_encoding=pos_encoding,
                        dropout=dropout,
                        rope_base=rope_base,
                    )
                )
                for _ in range(num_blocks)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)

    def _learned_pos_embed(self, num_patches: int) -> torch.Tensor:
        assert self.pos_embed is not None
        if num_patches + 1 == self.pos_embed.shape[1]:
            return self.pos_embed

        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:]
        old_grid = int(patch_pos.shape[1] ** 0.5)
        new_grid = int(num_patches ** 0.5)
        patch_pos = patch_pos.reshape(1, old_grid, old_grid, self.d_model)
        patch_pos = patch_pos.permute(0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos,
            size=(new_grid, new_grid),
            mode="bicubic",
            align_corners=False,
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, self.d_model)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def _rope_positions(self, num_patches: int, device: torch.device):
        grid = int(num_patches ** 0.5)
        if self.pos_encoding == "rope_1d":
            return torch.arange(num_patches + 1, device=device)

        y_coords, x_coords = torch.meshgrid(
            torch.arange(grid, device=device),
            torch.arange(grid, device=device),
            indexing="ij",
        )
        x_coords = torch.cat([torch.zeros(1, device=device, dtype=torch.long), x_coords.flatten()])
        y_coords = torch.cat([torch.zeros(1, device=device, dtype=torch.long), y_coords.flatten()])
        return x_coords, y_coords

    def forward(self, x: torch.Tensor, return_all_tokens: bool = False) -> torch.Tensor:
        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        positions = self._rope_positions(x.shape[1] - 1, x.device)
        if self.pos_encoding == "learned":
            x = x + self._learned_pos_embed(x.shape[1] - 1).to(dtype=x.dtype)
            for block in self.blocks:
                x = block(x)
        else:
            for block in self.blocks:
                x = block(x, positions)
        x = self.ln_f(x)
        if return_all_tokens:
            return x
        return x[:, 0]
