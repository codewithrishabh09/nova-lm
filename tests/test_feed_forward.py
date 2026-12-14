import torch
import pytest

from nova.model.feed_forward import FeedForward


def test_feed_forward_output_shape():
    network = FeedForward(
        embedding_dim=16,
    )

    x = torch.randn(
        2,
        8,
        16,
    )

    output = network(x)

    assert output.shape == (
        2,
        8,
        16,
    )


def test_feed_forward_is_finite():
    network = FeedForward(
        embedding_dim=16,
    )

    x = torch.randn(
        2,
        8,
        16,
    )

    output = network(x)

    assert torch.isfinite(output).all()


def test_invalid_embedding_dimension():
    with pytest.raises(ValueError):
        FeedForward(
            embedding_dim=0,
        )


def test_invalid_expansion_factor():
    with pytest.raises(ValueError):
        FeedForward(
            embedding_dim=16,
            expansion_factor=0,
        )