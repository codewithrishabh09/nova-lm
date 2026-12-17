import torch


def set_seed(seed: int) -> None:
    if seed < 0:
        raise ValueError(
            "seed must be non-negative"
        )

    torch.manual_seed(seed)