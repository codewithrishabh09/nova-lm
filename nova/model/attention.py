import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    """
    Single-head causal self-attention.

    This implementation intentionally keeps the architecture simple
    so that the attention mechanism is easy to understand.
    """

    def __init__(
        self,
        embedding_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.embedding_dim = embedding_dim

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

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x:
                Shape (batch_size, sequence_length, embedding_dim)

        Returns:
            Output tensor with the same shape as x.
        """

        batch_size, sequence_length, embedding_dim = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Attention scores.
        scores = q @ k.transpose(-2, -1)

        # Scale attention scores.
        scores = scores / math.sqrt(embedding_dim)

        # Create causal mask.
        mask = torch.tril(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device,
                dtype=torch.bool,
            )
        )

        # Prevent tokens from seeing future tokens.
        scores = scores.masked_fill(
            ~mask,
            float("-inf"),
        )

        # Convert scores into probabilities.
        attention_weights = torch.softmax(
            scores,
            dim=-1,
        )

        attention_weights = self.dropout(
            attention_weights,
        )

        # Weighted combination of values.
        output = attention_weights @ v

        return output