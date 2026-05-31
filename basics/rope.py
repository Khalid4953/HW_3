"""Rotary Position Embeddings — §6.

You implement: RoPE1D, RoPE2D.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RoPE1D(nn.Module):
    """1D Rotary Position Embedding.

    For a vector x at position m, RoPE groups dimensions into d/2 pairs and
    rotates each pair (x_{2i}, x_{2i+1}) by angle m * theta_i, where
        theta_i = base ** (-2i / head_dim).

    Apply RoPE to queries and keys (not values) inside attention, before
    computing q @ k^T.

    Args:
        head_dim:    Dimensionality of each attention head. Must be even.
        max_seq_len: Maximum sequence length to precompute angles for.
        base:        Base of the geometric progression (typically 10_000).

    Forward:
        x:         (B, num_heads, T, head_dim)
        positions: (T,) integer tensor of token positions.
        returns:   (B, num_heads, T, head_dim) with RoPE applied.
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        freqs = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def _extend_cache(self, max_seq_len: int) -> None:
        if max_seq_len <= self.max_seq_len:
            return
        device = self.cos_cached.device
        inv_freq = self.base ** (
            -torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim
        )
        freqs = torch.outer(torch.arange(max_seq_len, device=device).float(), inv_freq)
        self.cos_cached = freqs.cos()
        self.sin_cached = freqs.sin()
        self.max_seq_len = max_seq_len

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if positions.numel() > 0:
            self._extend_cache(int(positions.max().item()) + 1)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        positions = positions.to(device=x.device)
        cos = self.cos_cached[positions].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[positions].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)

        out = torch.empty_like(x)
        out[..., 0::2] = x_even * cos - x_odd * sin
        out[..., 1::2] = x_even * sin + x_odd * cos
        return out


class RoPE2D(nn.Module):
    """2D Rotary Position Embedding for image patches.

    Splits head_dim in half. The first half rotates by the patch's x-coordinate
    using 1D RoPE; the second half rotates by the patch's y-coordinate. After
    rotation, dot products depend on the 2D *relative* offset between patches.

    Args:
        head_dim:  Must be divisible by 4 (since each half is split into
                   real/imaginary pairs).
        grid_size: Maximum grid side (patches per row).
        base:      Base of the geometric progression.

    Forward:
        x:        (B, num_heads, T, head_dim)
        x_coords: (T,) integer tensor of x positions on the grid.
        y_coords: (T,) integer tensor of y positions on the grid.
        returns:  (B, num_heads, T, head_dim) with 2D RoPE applied.
    """

    def __init__(self, head_dim: int, grid_size: int, base: float = 10_000.0) -> None:
        super().__init__()
        assert head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
        self.head_dim = head_dim
        self.grid_size = grid_size
        self.base = base

        half_dim = head_dim // 2
        inv_freq = base ** (-torch.arange(0, half_dim, 2).float() / half_dim)
        freqs = torch.outer(torch.arange(grid_size).float(), inv_freq)
        self.register_buffer("cos_x_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_x_cached", freqs.sin(), persistent=False)
        self.register_buffer("cos_y_cached", freqs.cos().clone(), persistent=False)
        self.register_buffer("sin_y_cached", freqs.sin().clone(), persistent=False)

    def _extend_cache(self, grid_size: int) -> None:
        if grid_size <= self.grid_size:
            return
        device = self.cos_x_cached.device
        half_dim = self.head_dim // 2
        inv_freq = self.base ** (
            -torch.arange(0, half_dim, 2, device=device).float() / half_dim
        )
        freqs = torch.outer(torch.arange(grid_size, device=device).float(), inv_freq)
        self.cos_x_cached = freqs.cos()
        self.sin_x_cached = freqs.sin()
        self.cos_y_cached = freqs.cos().clone()
        self.sin_y_cached = freqs.sin().clone()
        self.grid_size = grid_size

    def forward(
        self,
        x: torch.Tensor,
        x_coords: torch.Tensor,
        y_coords: torch.Tensor,
    ) -> torch.Tensor:
        if x_coords.numel() > 0 or y_coords.numel() > 0:
            max_coord = max(
                int(x_coords.max().item()) if x_coords.numel() > 0 else 0,
                int(y_coords.max().item()) if y_coords.numel() > 0 else 0,
            )
            self._extend_cache(max_coord + 1)
        x_half, y_half = x.chunk(2, dim=-1)
        x_even, x_odd = x_half[..., 0::2], x_half[..., 1::2]
        y_even, y_odd = y_half[..., 0::2], y_half[..., 1::2]

        x_coords = x_coords.to(device=x.device)
        y_coords = y_coords.to(device=x.device)
        cos_x = self.cos_x_cached[x_coords].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        sin_x = self.sin_x_cached[x_coords].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        cos_y = self.cos_y_cached[y_coords].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        sin_y = self.sin_y_cached[y_coords].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)

        out_x = torch.stack(
            (x_even * cos_x - x_odd * sin_x, x_even * sin_x + x_odd * cos_x),
            dim=-1,
        ).flatten(-2)
        out_y = torch.stack(
            (y_even * cos_y - y_odd * sin_y, y_even * sin_y + y_odd * cos_y),
            dim=-1,
        ).flatten(-2)
        return torch.cat((out_x, out_y), dim=-1)
