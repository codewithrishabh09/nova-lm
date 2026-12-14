import torch
from torch import nn

from nova.model.attention import MultiHeadCausalSelfAttention
from nova.model.feed_forward import FeedForward


class TransformerBlock(nn.Module):
    """
    Decoder-style Transformer block.

    Architecture:

        x
        │
        ├── LayerNorm
        │
        ├── Multi-Head Causal Attention
        │
        └── Residual Add
                │
                ├── LayerNorm
                │
                ├── Feed Forward
                │
                └── Residual Add
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        expansion_factor: int = 4,
    ) -> None:
        super().__init__()

        self.layer_norm_1 = nn.LayerNorm(
            embedding_dim,
        )

        self.attention = MultiHeadCausalSelfAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.layer_norm_2 = nn.LayerNorm(
            embedding_dim,
        )

        self.feed_forward = FeedForward(
            embedding_dim=embedding_dim,
            expansion_factor=expansion_factor,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # Pre-normalization + attention + residual.
        x = x + self.attention(
            self.layer_norm_1(x)
        )

        # Pre-normalization + feed-forward + residual.
        x = x + self.feed_forward(
            self.layer_norm_2(x)
        )

        return x