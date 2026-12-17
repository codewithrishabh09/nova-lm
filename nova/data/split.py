from collections.abc import Sequence

import torch


def train_val_split(
    tokens: torch.Tensor | Sequence[int],
    train_ratio: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Accept plain lists of token ids (e.g. tokenizer.encode output).
    if not isinstance(tokens, torch.Tensor):
        tokens = torch.tensor(
            list(tokens),
            dtype=torch.long,
        )

    if tokens.ndim != 1:
        raise ValueError("tokens must be a 1D tensor")

    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")

    split_index = int(len(tokens) * train_ratio)

    if split_index <= 0 or split_index >= len(tokens):
        raise ValueError(
            "train_ratio produces an empty train or validation split"
        )

    train_tokens = tokens[:split_index]
    val_tokens = tokens[split_index:]

    return train_tokens, val_tokens