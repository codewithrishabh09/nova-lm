import torch

from nova.model.transformer_block import TransformerBlock


def test_transformer_block_output_shape():
    block = TransformerBlock(
        embedding_dim=16,
        num_heads=4,
    )

    x = torch.randn(
        2,
        8,
        16,
    )

    output = block(x)

    assert output.shape == (
        2,
        8,
        16,
    )


def test_transformer_block_is_finite():
    block = TransformerBlock(
        embedding_dim=16,
        num_heads=4,
    )

    x = torch.randn(
        2,
        8,
        16,
    )

    output = block(x)

    assert torch.isfinite(output).all()


def test_transformer_block_supports_different_sequence_lengths():
    block = TransformerBlock(
        embedding_dim=16,
        num_heads=4,
    )

    x = torch.randn(
        1,
        4,
        16,
    )

    output = block(x)

    assert output.shape == (
        1,
        4,
        16,
    )


def test_transformer_block_preserves_dtype():
    block = TransformerBlock(
        embedding_dim=16,
        num_heads=4,
    )

    x = torch.randn(
        1,
        4,
        16,
        dtype=torch.float32,
    )

    output = block(x)

    assert output.dtype == x.dtype