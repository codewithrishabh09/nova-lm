import pytest
import torch

from nova.inference.sampling import sample_next_token


def test_sample_next_token_shape() -> None:
    logits = torch.randn(2, 21)

    token = sample_next_token(logits)

    assert token.shape == (2, 1)
    assert token.dtype == torch.long


def test_top_k_sampling_shape() -> None:
    logits = torch.randn(2, 21)

    token = sample_next_token(
        logits,
        top_k=5,
    )

    assert token.shape == (2, 1)


def test_temperature_must_be_positive() -> None:
    logits = torch.randn(1, 21)

    with pytest.raises(ValueError):
        sample_next_token(
            logits,
            temperature=0,
        )


def test_top_k_must_be_positive() -> None:
    logits = torch.randn(1, 21)

    with pytest.raises(ValueError):
        sample_next_token(
            logits,
            top_k=0,
        )


def test_sampling_requires_2d_logits() -> None:
    logits = torch.randn(21)

    with pytest.raises(ValueError):
        sample_next_token(logits)