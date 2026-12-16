import torch

from nova.config import NOVAConfig
from nova.data.language_dataset import LanguageModelDataset
from nova.data.split import train_val_split
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer
from nova.training.checkpoint import save_checkpoint
from nova.training.evaluate import estimate_loss


DATA_PATH = "data/raw/tiny.txt"
CHECKPOINT_PATH = "checkpoints/nova-lm.pt"

BLOCK_SIZE = 8
TRAIN_RATIO = 0.8
BATCH_SIZE = 2
MAX_STEPS = 300
LEARNING_RATE = 3e-3
LOG_INTERVAL = 25


def to_list(tokens) -> list[int]:
    """LanguageModelDataset expects a plain list of ints."""
    if isinstance(tokens, torch.Tensor):
        return tokens.tolist()
    return list(tokens)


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

    with open(
        DATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        text = file.read()

    tokenizer = CharacterTokenizer(text)

    tokens = torch.tensor(
        tokenizer.encode(text),
        dtype=torch.long,
    )

    train_tokens, val_tokens = train_val_split(
        tokens,
        train_ratio=TRAIN_RATIO,
    )

    if len(train_tokens) <= BLOCK_SIZE or len(val_tokens) <= BLOCK_SIZE:
        raise SystemExit(
            f"Split too small: train={len(train_tokens)}, "
            f"val={len(val_tokens)}, BLOCK_SIZE={BLOCK_SIZE}. "
            "Use a longer data/raw/tiny.txt, a smaller BLOCK_SIZE, "
            "or a lower TRAIN_RATIO."
        )

    train_dataset = LanguageModelDataset(
        token_ids=to_list(train_tokens),
        block_size=BLOCK_SIZE,
    )

    val_dataset = LanguageModelDataset(
        token_ids=to_list(val_tokens),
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

    last_train_loss = 0.0
    last_val_loss = 0.0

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
            last_train_loss = estimate_loss(
                model,
                inputs,
                targets,
            )

            val_inputs, val_targets = get_batch(
                val_dataset,
                BATCH_SIZE,
            )

            last_val_loss = estimate_loss(
                model,
                val_inputs,
                val_targets,
            )

            print(
                f"step={step:04d} "
                f"train_loss={last_train_loss:.4f} "
                f"val_loss={last_val_loss:.4f}"
            )

    save_checkpoint(
        path=CHECKPOINT_PATH,
        model=model,
        optimizer=optimizer,
        step=MAX_STEPS,
        train_loss=last_train_loss,
        val_loss=last_val_loss,
        tokenizer=tokenizer,
    )

    print()
    print("Training complete.")
    print(f"Checkpoint saved to: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()