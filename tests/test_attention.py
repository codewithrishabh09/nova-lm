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


def test_attention_cannot_see_future_tokens():
    torch.manual_seed(42)

    attention = CausalSelfAttention(
        embedding_dim=8,
    )
    attention.eval()

    x = torch.randn(
        1,
        4,
        8,
    )

    x_changed = x.clone()

    # Change only the final token.
    x_changed[:, 3, :] += 100.0

    output = attention(x)
    changed_output = attention(x_changed)

    # Earlier positions must not change because they cannot
    # attend to future tokens.
    assert torch.allclose(
        output[:, :3, :],
        changed_output[:, :3, :],
        atol=1e-5,
    )