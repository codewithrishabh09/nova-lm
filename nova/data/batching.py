import torch


def sample_batch(
    *,
    tokens: torch.Tensor,
    block_size: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random next-token training windows from a token tensor."""
    if tokens.ndim != 1:
        raise ValueError("tokens must be a one-dimensional tensor")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    max_start = tokens.numel() - block_size
    if max_start <= 0:
        raise ValueError("tokens must contain more tokens than block_size")

    starts = torch.randint(
        max_start,
        (batch_size,),
        device=tokens.device,
    )
    offsets = torch.arange(block_size, device=tokens.device)
    positions = starts[:, None] + offsets[None, :]

    inputs = tokens[positions]
    targets = tokens[positions + 1]
    return inputs, targets
