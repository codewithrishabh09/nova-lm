import math

import pytest

from nova.training.evaluation import (
    perplexity_from_loss,
)


def test_perplexity_from_zero_loss() -> None:
    assert perplexity_from_loss(0.0) == 1.0


def test_perplexity_from_known_loss() -> None:
    loss = 2.0

    perplexity = perplexity_from_loss(loss)

    assert perplexity == pytest.approx(
        math.exp(2.0)
    )


def test_perplexity_from_small_loss() -> None:
    loss = 0.5

    perplexity = perplexity_from_loss(loss)

    assert perplexity == pytest.approx(
        math.exp(0.5)
    )


def test_perplexity_increases_with_loss() -> None:
    lower_loss = perplexity_from_loss(1.0)
    higher_loss = perplexity_from_loss(2.0)

    assert higher_loss > lower_loss


def test_negative_loss_raises() -> None:
    with pytest.raises(
        ValueError,
        match="loss must be >= 0",
    ):
        perplexity_from_loss(-1.0)


def test_nan_loss_raises() -> None:
    with pytest.raises(
        ValueError,
        match="loss must be finite",
    ):
        perplexity_from_loss(float("nan"))


def test_positive_infinity_loss_raises() -> None:
    with pytest.raises(
        ValueError,
        match="loss must be finite",
    ):
        perplexity_from_loss(float("inf"))


def test_negative_infinity_loss_raises() -> None:
    with pytest.raises(
        ValueError,
        match="loss must be finite",
    ):
        perplexity_from_loss(float("-inf"))


def test_extremely_large_loss_raises() -> None:
    with pytest.raises(
        ValueError,
        match="loss is too large",
    ):
        perplexity_from_loss(1000.0)