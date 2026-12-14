import torch
import pytest

from nova.model.attention import MultiHeadCausalSelfAttention


def test_multi_head_attention_output_shape():
    attention = MultiHeadCausalSelfAttention(
        embedding_dim=16,
        num_heads=4,
    )

    x = torch.randn(
        2,
        8,
        16,
    )

    output = attention(x)

    assert output.shape == (
        2,
        8,
        16,
    )


def test_multi_head_attention_is_finite():
    attention = MultiHeadCausalSelfAttention(
        embedding_dim=16,
        num_heads=4,
    )

    x = torch.randn(
        2,
        8,
        16,
    )

    output = attention(x)

    assert torch.isfinite(output).all()


def test_invalid_head_configuration():
    with pytest.raises(ValueError):
        MultiHeadCausalSelfAttention(
            embedding_dim=15,
            num_heads=4,
        )


def test_attention_supports_different_sequence_lengths():
    attention = MultiHeadCausalSelfAttention(
        embedding_dim=16,
        num_heads=4,
    )

    x = torch.randn(
        1,
        4,
        16,
    )

    output = attention(x)

    assert output.shape == (
        1,
        4,
        16,
    )


def test_attention_cannot_see_future_tokens():
    torch.manual_seed(42)

    attention = MultiHeadCausalSelfAttention(
        embedding_dim=16,
        num_heads=4,
    )

    attention.eval()

    x = torch.randn(
        1,
        4,
        16,
    )

    x_changed = x.clone()

    # Modify only the final token.
    x_changed[:, 3, :] += 100.0

    output = attention(x)

    changed_output = attention(
        x_changed,
    )

    # Earlier positions must not change.
    assert torch.allclose(
        output[:, :3, :],
        changed_output[:, :3, :],
        atol=1e-5,
    )


def test_attention_is_deterministic_in_eval_mode():
    torch.manual_seed(42)

    attention = MultiHeadCausalSelfAttention(
        embedding_dim=16,
        num_heads=4,
    )

    attention.eval()

    x = torch.randn(
        1,
        8,
        16,
    )

    output_one = attention(x)
    output_two = attention(x)

    assert torch.allclose(
        output_one,
        output_two,
    )