import pytest
import torch
from torch import nn

from nova.training.evaluate import average_loss, estimate_loss


class TinyModel(nn.Module):
    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del inputs

        logits = torch.zeros(
            targets.shape[0],
            targets.shape[1],
            4,
        )

        loss = torch.tensor(2.0)

        return logits, loss


def test_estimate_loss_returns_float() -> None:
    model = TinyModel()

    inputs = torch.zeros(
        (2, 4),
        dtype=torch.long,
    )

    targets = torch.zeros(
        (2, 4),
        dtype=torch.long,
    )

    loss = estimate_loss(
        model,
        inputs,
        targets,
    )

    assert isinstance(loss, float)
    assert loss == pytest.approx(2.0)


def test_estimate_loss_sets_model_to_eval() -> None:
    model = TinyModel()
    model.train()

    inputs = torch.zeros(
        (2, 4),
        dtype=torch.long,
    )

    targets = torch.zeros(
        (2, 4),
        dtype=torch.long,
    )

    estimate_loss(
        model,
        inputs,
        targets,
    )

    assert model.training is True


def test_average_loss() -> None:
    losses = [
        1.0,
        2.0,
        3.0,
    ]

    result = average_loss(losses)

    assert result == pytest.approx(2.0)


def test_average_loss_single_value() -> None:
    result = average_loss([4.5])

    assert result == pytest.approx(4.5)


def test_average_loss_rejects_empty_list() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        average_loss([])


def test_average_loss_handles_float_values() -> None:
    losses = [
        1.25,
        1.75,
        2.00,
        3.00,
    ]

    result = average_loss(losses)

    assert result == pytest.approx(2.0)