import torch

from nova.config import NOVAConfig
from nova.data.language_dataset import LanguageModelDataset
from nova.data.split import train_val_split
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer
from nova.training.evaluate import estimate_loss


DATA_PATH = "data/raw/tiny.txt"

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
        x, y = dataset[index]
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

    tokens = torch.tensor(
        tokenizer.encode(text),
        dtype=torch.long,
    )

    train_tokens, val_tokens = train_val_split(
        tokens,
        train_ratio=0.9,
    )

    block_size = 16

    train_dataset = LanguageModelDataset(
        tokens=train_tokens,
        block_size=block_size,
    )

    val_dataset = LanguageModelDataset(
        tokens=val_tokens,
        block_size=block_size,
    )

    config = NOVAConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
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
    print(f"Vocabulary       : {config.vocab_size}")
    print(f"Train tokens     : {len(train_tokens)}")
    print(f"Validation tokens: {len(val_tokens)}")
    print(f"Train samples    : {len(train_dataset)}")
    print(f"Val samples      : {len(val_dataset)}")
    print(
        f"Parameters       : "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )
    print(f"Steps            : {MAX_STEPS}")
    print()

    for step in range(MAX_STEPS):
        inputs, targets = get_batch(
            train_dataset,
            BATCH_SIZE,
        )

        optimizer.zero_grad()

        _, loss = model(
            inputs,
            targets,
        )

        if loss is None:
            raise RuntimeError(
                "Training loss was not computed"
            )

        loss.backward()

        optimizer.step()

        if step % LOG_INTERVAL == 0:
            train_loss = estimate_loss(
                model,
                inputs,
                targets,
            )

            val_inputs, val_targets = get_batch(
                val_dataset,
                BATCH_SIZE,
            )

            val_loss = estimate_loss(
                model,
                val_inputs,
                val_targets,
            )

            print(
                f"step={step:04d} "
                f"train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f}"
            )

    print()
    print("Training complete.")


if __name__ == "__main__":
    main()