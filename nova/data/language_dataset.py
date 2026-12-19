import torch
from torch.utils.data import Dataset


class LanguageModelDataset(Dataset):
    """
    Dataset for causal language modeling.

    For a sequence:

        [a, b, c, d]

    the input becomes:

        [a, b, c]

    and the target becomes:

        [b, c, d]
    """

    def __init__(
        self,
        token_ids: list[int],
        block_size: int,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")

        if len(token_ids) <= block_size:
            raise ValueError(
                "token_ids must contain more tokens than block_size"
            )

        self.data = torch.as_tensor(
            token_ids,
            dtype=torch.long,
        ).clone()

        self.block_size = block_size

    @property
    def tokens(self) -> torch.Tensor:
        """Return the underlying token sequence for vectorized sampling."""
        return self.data

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[
            index : index + self.block_size
        ]

        y = self.data[
            index + 1 : index + self.block_size + 1
        ]

        return x, y