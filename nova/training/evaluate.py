import torch

from nova.model.nova_lm import NOVALM


@torch.no_grad()
def estimate_loss(
    model: NOVALM,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    was_training = model.training

    model.eval()

    _, loss = model(
        inputs,
        targets,
    )

    if loss is None:
        raise RuntimeError("Model did not return a loss")

    loss_value = loss.item()

    if was_training:
        model.train()

    return loss_value