"""Multi-head gated attention MIL model for slide-level age regression."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

LEGACY_UNUSED_KEY_PREFIXES = ("proj_cls.", "proj_mean.", "proj_moco.")


class AttentionMIL(nn.Module):
    """Multi-head gated attention multiple-instance learning regressor.

    Args:
        input_dim: Input tile feature dimensionality (512 after whitened PCA).
        hidden_dim: Projected tile representation dimensionality.
        head_hidden: First hidden layer width of the regression MLP.
        num_heads: Number of gated attention heads.
        dropout_fc: Dropout rate for projection and regression layers.
        dropout_atn: Dropout rate inside each attention head.
        use_pos_enc: Whether to add sinusoidal 2D tile coordinate encoding.
        use_proj_layernorm: Whether to apply LayerNorm after tile projection.
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 384,
        head_hidden: int = 256,
        num_heads: int = 4,
        dropout_fc: float = 0.3,
        dropout_atn: float = 0.3,
        use_pos_enc: bool = True,
        use_proj_layernorm: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.use_pos_enc = use_pos_enc

        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_fc),
        )
        self.proj_norm = nn.LayerNorm(hidden_dim) if use_proj_layernorm else None

        if self.use_pos_enc:
            self.pos_enc = nn.Sequential(
                nn.Linear(4, hidden_dim),
                nn.GELU(),
            )

        self.attention_V = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden_dim, self.head_dim), nn.Tanh())
                for _ in range(num_heads)
            ]
        )
        self.attention_U = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden_dim, self.head_dim), nn.Sigmoid())
                for _ in range(num_heads)
            ]
        )
        self.attention_w = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(dropout_atn),
                    nn.Linear(self.head_dim, 1),
                )
                for _ in range(num_heads)
            ]
        )

        self.regressor = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout_fc),
            nn.Linear(hidden_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_fc / 2),
            nn.Linear(head_hidden, head_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout_fc / 2),
            nn.Linear(head_hidden // 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.1)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)

    def _get_positional_encoding(self, coords: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if coords is None or not self.use_pos_enc:
            return None

        coords = coords.float()
        if coords.dim() == 1:
            coords = coords.unsqueeze(0)

        max_c = coords.max(dim=0, keepdim=True)[0].clamp(min=1e-6)
        coords_norm = coords / max_c

        x = coords_norm[:, 0:1]
        y = coords_norm[:, 1:2]

        two_pi = 2.0 * math.pi
        pe = torch.cat(
            [
                torch.sin(two_pi * x),
                torch.cos(two_pi * x),
                torch.sin(two_pi * y),
                torch.cos(two_pi * y),
            ],
            dim=1,
        )
        return self.pos_enc(pe)

    def forward(
        self,
        h: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass on a single slide bag.

        Args:
            h: Tile feature tensor of shape ``(num_tiles, input_dim)``.
            coords: Optional tile coordinates of shape ``(num_tiles, 2)``.

        Returns:
            Tuple of ``(prediction, attention_weights, slide_embedding)`` with shapes
            ``(1, 1)``, ``(1, num_tiles)``, and ``(1, head_hidden // 2)``.
        """
        projected = self.proj(h.float())
        if self.proj_norm is not None:
            projected = self.proj_norm(projected)

        if self.use_pos_enc and coords is not None:
            pos_emb = self._get_positional_encoding(coords)
            if pos_emb is not None and pos_emb.shape[0] == projected.shape[0]:
                projected = projected + pos_emb

        attn_heads = []
        for i in range(self.num_heads):
            a_v = self.attention_V[i](projected)
            a_u = self.attention_U[i](projected)
            a = self.attention_w[i](a_v * a_u)
            attn_heads.append(torch.softmax(a, dim=0))

        attention_weights = torch.mean(torch.stack(attn_heads), dim=0)
        pooled = torch.sum(projected * attention_weights, dim=0, keepdim=True)

        embed = self.regressor[:-1](pooled)
        prediction = self.regressor[-1](embed)
        return prediction, attention_weights.transpose(0, 1), embed


def load_checkpoint(
    model: AttentionMIL,
    checkpoint_path: str,
    device: torch.device,
) -> AttentionMIL:
    """Load model weights from a checkpoint file, ignoring legacy unused projection keys."""
    try:
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=device)

    filtered_state = {
        k: v
        for k, v in state_dict.items()
        if not k.startswith(LEGACY_UNUSED_KEY_PREFIXES)
    }
    model.load_state_dict(filtered_state, strict=True)
    return model
