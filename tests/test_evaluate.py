import torch

from nova.config import NOVAConfig
from nova.model.nova_lm import NOVALM
from nova.training.evaluate import estimate_loss


def test_estimate_loss_returns_finite_value() -> None:
    config = NOVAConfig(
        vocab_size=21,
        block_size=16,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    model = NOVALM(config)

    inputs = torch.randint(
        0,
        config.vocab_size,
        (2, 8),
    )

    targets = torch.randint(
        0,
        config.vocab_size,
        (2, 8),
    )

    loss = estimate_loss(
        model,
        inputs,
        targets,
    )

    assert isinstance(loss, float)
    assert torch.isfinite(
        torch.tensor(loss)
    )


def test_estimate_loss_restores_training_mode() -> None:
    config = NOVAConfig(
        vocab_size=21,
        block_size=16,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
    )

    model = NOVALM(config)

    model.train()

    inputs = torch.randint(
        0,
        config.vocab_size,
        (2, 8),
    )

    targets = torch.randint(
        0,
        config.vocab_size,
        (2, 8),
    )

    estimate_loss(
        model,
        inputs,
        targets,
    )

    assert model.training