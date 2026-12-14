import torch

from nova.model.attention import CausalSelfAttention


def main() -> None:
    torch.manual_seed(42)

    batch_size = 1
    sequence_length = 4
    embedding_dim = 8

    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim,
    )

    attention = CausalSelfAttention(
        embedding_dim=embedding_dim,
    )

    output = attention(x)

    print("=" * 50)
    print("NOVA-LM SELF-ATTENTION")
    print("=" * 50)

    print(f"Input shape  : {tuple(x.shape)}")
    print(f"Output shape : {tuple(output.shape)}")

    print()
    print("Input:")
    print(x)

    print()
    print("Output:")
    print(output)


if __name__ == "__main__":
    main()
    