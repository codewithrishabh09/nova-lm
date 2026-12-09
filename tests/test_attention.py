import torch

from nova.model.attention import CausalSelfAttention


def test_attention_output_shape():
    batch_size = 2
    sequence_length = 8
    embedding_dim = 16

    attention = CausalSelfAttention(
        embedding_dim=embedding_dim,
    )

    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim,
    )

    output = attention(x)

    assert output.shape == (
        batch_size,
        sequence_length,
        embedding_dim,
    )


def test_attention_is_finite():
    attention = CausalSelfAttention(
        embedding_dim=16,
    )

    x = torch.randn(
        2,
        8,
        16,
    )

    output = attention(x)

    assert torch.isfinite(output).all()


def test_attention_supports_different_sequence_lengths():
    attention = CausalSelfAttention(
        embedding_dim=16,
    )

    x = torch.randn(
        1,
        4,
        16,
    )

    output = attention(x)

    assert output.shape == (1, 4, 16)