import torch

from nova.config import NOVAConfig
from nova.data.language_dataset import LanguageModelDataset
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer


DATA_PATH = "data/raw/tiny.txt"

BLOCK_SIZE = 16
BATCH_SIZE = 2
MAX_STEPS = 300
LEARNING_RATE = 3e-3
LOG_INTERVAL = 25


def get_batch(
    dataset: LanguageModelDataset,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.randint(
        0,
        len(dataset),
        (batch_size,),
    )

    inputs = []
    targets = []

    for index in indices:
        x, y = dataset[int(index)]
        inputs.append(x)
        targets.append(y)

    return (
        torch.stack(inputs),
        torch.stack(targets),
    )


def main() -> None:
    torch.manual_seed(42)

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        text = file.read()

    tokenizer = CharacterTokenizer(text)

    # The dataset expects a plain list of ints and builds the tensor itself.
    token_ids = tokenizer.encode(text)

    dataset = LanguageModelDataset(
        token_ids=token_ids,
        block_size=BLOCK_SIZE,
    )

    config = NOVAConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=BLOCK_SIZE,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    model = NOVALM(config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    model.train()

    print("Starting NOVA-LM training")
    print(f"Vocabulary : {config.vocab_size}")
    print(f"Dataset samples : {len(dataset)}")
    print(f"Parameters : {sum(p.numel() for p in model.parameters()):,}")
    print(f"Steps : {MAX_STEPS}")
    print()

    for step in range(MAX_STEPS):
        inputs, targets = get_batch(
            dataset,
            BATCH_SIZE,
        )

        optimizer.zero_grad()

        _, loss = model(
            inputs,
            targets,
        )

        if loss is None:
            raise RuntimeError("Training loss was not computed")

        loss.backward()

        optimizer.step()

        if step % LOG_INTERVAL == 0:
            print(
                f"step={step:04d} "
                f"loss={loss.item():.4f}"
            )

    print()
    print("Training complete.")


if __name__ == "__main__":
    main()