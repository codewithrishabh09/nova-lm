import torch
from torch import nn


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """
    Estimate model loss for a single batch.

    This function remains lightweight and is useful when
    evaluating a specific batch directly.
    """
    was_training = model.training
    model.eval()

    _, loss = model(
        inputs,
        targets,
    )

    if loss is None:
        raise RuntimeError("Model did not return a loss")

    if was_training:
        model.train()

    return loss.item()


def average_loss(losses: list[float]) -> float:
    """
    Calculate the average loss across multiple evaluation batches.
    """
    if not losses:
        raise ValueError("losses must not be empty")

    return sum(losses) / len(losses)