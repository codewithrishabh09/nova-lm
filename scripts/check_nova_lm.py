import torch

from nova.config import NOVAConfig
from nova.model.nova_lm import NOVALM


def main() -> None:
    config = NOVAConfig(
        vocab_size=21,
        block_size=16,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    model = NOVALM(config)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Parameters : {parameter_count:,}")

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (1, 8),
    )

    targets = torch.randint(
        0,
        config.vocab_size,
        (1, 8),
    )

    logits, loss = model(
        input_ids,
        targets,
    )

    print(f"Input shape : {tuple(input_ids.shape)}")
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"Loss        : {loss.item():.4f}")

    generated = model.generate(
        input_ids[:, :4],
        max_new_tokens=8,
    )

    print(f"Generated shape: {tuple(generated.shape)}")
    print(f"Generated IDs  : {generated.tolist()}")


if __name__ == "__main__":
    main()