from pathlib import Path

import torch

from nova.config import NOVAConfig
from nova.data.language_dataset import LanguageModelDataset
from nova.data.split import train_val_split
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer
from nova.training.trainer import Trainer, TrainingConfig
from nova.utils.reproducibility import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "tiny.txt"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "nova-lm.pt"

SEED = 42

BLOCK_SIZE = 8
TRAIN_RATIO = 0.8


def load_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Training data not found: {path}")

    return path.read_text(encoding="utf-8")


def to_list(tokens) -> list[int]:
    """LanguageModelDataset expects a plain list of ints."""
    if isinstance(tokens, torch.Tensor):
        return tokens.tolist()

    return list(tokens)


def build_datasets(
    tokenizer: CharacterTokenizer,
    text: str,
) -> tuple[LanguageModelDataset, LanguageModelDataset]:
    tokens = tokenizer.encode(text)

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

    return train_dataset, val_dataset


def main() -> None:
    set_seed(SEED)

    print("Loading training data...")
    text = load_text(DATA_PATH)

    # The tokenizer builds its vocabulary from the text in its constructor.
    tokenizer = CharacterTokenizer(text)

    print(f"Vocabulary size: {tokenizer.vocab_size}")

    train_dataset, val_dataset = build_datasets(tokenizer, text)

    model_config = NOVAConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=BLOCK_SIZE,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    training_config = TrainingConfig(
        max_steps=300,
        batch_size=2,
        learning_rate=3e-3,
        log_interval=25,
        gradient_clip=1.0,
    )

    model = NOVALM(model_config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        config=training_config,
        checkpoint_path=CHECKPOINT_PATH,
    )

    print("Starting training...")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Max steps: {training_config.max_steps}")
    print(f"Batch size: {training_config.batch_size}")
    print()

    trainer.train()

    print()
    print("Training complete.")
    print(f"Checkpoint saved to: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()