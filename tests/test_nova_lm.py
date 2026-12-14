import pytest
import torch

from nova.config import NOVAConfig
from nova.model.nova_lm import NOVALM


@pytest.fixture
def config() -> NOVAConfig:
    return NOVAConfig(
        vocab_size=21,
        block_size=16,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )


@pytest.fixture
def model(config: NOVAConfig) -> NOVALM:
    return NOVALM(config)


def test_model_output_shape(
    model: NOVALM,
) -> None:
    input_ids = torch.randint(
        0,
        21,
        (2, 8),
    )

    logits, loss = model(input_ids)

    assert logits.shape == (2, 8, 21)
    assert loss is None


def test_model_loss_is_finite(
    model: NOVALM,
) -> None:
    input_ids = torch.randint(
        0,
        21,
        (2, 8),
    )

    targets = torch.randint(
        0,
        21,
        (2, 8),
    )

    logits, loss = model(
        input_ids,
        targets,
    )

    assert logits.shape == (2, 8, 21)
    assert loss is not None
    assert torch.isfinite(loss)


def test_generation_shape(
    model: NOVALM,
) -> None:
    input_ids = torch.randint(
        0,
        21,
        (1, 4),
    )

    generated = model.generate(
        input_ids,
        max_new_tokens=5,
    )

    assert generated.shape == (1, 9)


def test_generation_handles_long_context(
    model: NOVALM,
) -> None:
    input_ids = torch.randint(
        0,
        21,
        (1, 16),
    )

    generated = model.generate(
        input_ids,
        max_new_tokens=4,
    )

    assert generated.shape == (1, 20)


def test_sequence_longer_than_block_size_fails(
    model: NOVALM,
) -> None:
    input_ids = torch.randint(
        0,
        21,
        (1, 17),
    )

    with pytest.raises(ValueError):
        model(input_ids)


def test_invalid_input_dtype_fails(
    model: NOVALM,
) -> None:
    input_ids = torch.randint(
        0,
        21,
        (1, 8),
    ).float()

    with pytest.raises(ValueError):
        model(input_ids)


def test_invalid_config_fails() -> None:
    with pytest.raises(ValueError):
        NOVAConfig(
            vocab_size=21,
            embedding_dim=15,
            num_heads=4,
        )


def test_parameter_count_is_small(
    model: NOVALM,
) -> None:
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert parameter_count < 50_000