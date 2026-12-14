import math

import torch
from torch import nn


class MultiHeadCausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Input:
        (batch_size, sequence_length, embedding_dim)

    Output:
        (batch_size, sequence_length, embedding_dim)
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if embedding_dim <= 0:
            raise ValueError(
                "embedding_dim must be positive"
            )

        if num_heads <= 0:
            raise ValueError(
                "num_heads must be positive"
            )

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads"
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.query = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False,
        )

        self.key = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False,
        )

        self.value = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False,
        )

        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Split embedding dimension into attention heads.
        #
        # Before:
        # (B, T, C)
        #
        # After:
        # (B, num_heads, T, head_dim)

        q = q.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        k = k.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        v = v.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        # Attention scores.
        #
        # Q:
        # (B, H, T, D)
        #
        # K:
        # (B, H, T, D)
        #
        # Result:
        # (B, H, T, T)

        scores = q @ k.transpose(-2, -1)

        scores = scores / math.sqrt(self.head_dim)

        # Causal mask.
        mask = torch.tril(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device,
                dtype=torch.bool,
            )
        )

        scores = scores.masked_fill(
            ~mask,
            float("-inf"),
        )

        attention_weights = torch.softmax(
            scores,
            dim=-1,
        )

        attention_weights = self.dropout(
            attention_weights,
        )

        # Weighted values.
        #
        # (B, H, T, T)
        #       ×
        # (B, H, T, D)
        #
        # -> (B, H, T, D)

        output = attention_weights @ v

        # Move heads back together.
        #
        # (B, H, T, D)
        # -> (B, T, H, D)
        # -> (B, T, C)

        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            sequence_length,
            self.embedding_dim,
        )

        # Final projection.

        output = self.output_projection(output)

        return output