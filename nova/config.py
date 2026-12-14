from dataclasses import dataclass


@dataclass(frozen=True)
class NOVAConfig:
    vocab_size: int
    block_size: int = 16
    embedding_dim: int = 16
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if self.block_size <= 0:
            raise ValueError("block_size must be positive")

        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")

        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive")

        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")

        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads"
            )

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")