from torch import nn


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(
        self,
        embedding_dim: int,
        expansion_factor: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if embedding_dim <= 0:
            raise ValueError(
                "embedding_dim must be positive"
            )

        if expansion_factor <= 0:
            raise ValueError(
                "expansion_factor must be positive"
            )

        hidden_dim = embedding_dim * expansion_factor

        self.network = nn.Sequential(
            nn.Linear(
                embedding_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(
                hidden_dim,
                embedding_dim,
            ),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.network(x)