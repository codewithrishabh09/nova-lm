import torch

from nova.model.transformer_block import TransformerBlock


def main() -> None:
    torch.manual_seed(42)

    batch_size = 1
    sequence_length = 8
    embedding_dim = 16
    num_heads = 4

    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim,
    )

    block = TransformerBlock(
        embedding_dim=embedding_dim,
        num_heads=num_heads,
    )

    output = block(x)

    parameter_count = sum(
        parameter.numel()
        for parameter in block.parameters()
    )

    print("=" * 50)
    print("NOVA-LM TRANSFORMER BLOCK")
    print("=" * 50)

    print(
        f"Input shape      : {tuple(x.shape)}"
    )

    print(
        f"Output shape     : {tuple(output.shape)}"
    )

    print(
        f"Embedding dim    : {embedding_dim}"
    )

    print(
        f"Attention heads  : {num_heads}"
    )

    print(
        f"Head dimension   : "
        f"{embedding_dim // num_heads}"
    )

    print(
        f"Parameters       : {parameter_count}"
    )

    print()

    print("Output finite    :",
          torch.isfinite(output).all().item())


if __name__ == "__main__":
    main()