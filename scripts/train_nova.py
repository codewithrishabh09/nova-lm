from pathlib import Path

import torch

from nova.config import NOVAConfig
from nova.data.corpus import prepare_corpus
from nova.data.language_dataset import LanguageModelDataset
from nova.data.split import train_val_split
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer
from nova.training.checkpoint import load_checkpoint
from nova.training.trainer import Trainer, TrainingConfig
from nova.utils.reproducibility import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "tiny.txt"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "nova-lm.pt"

SEED = 42

# Set to True only when intentionally resuming training.
RESUME_FROM_CHECKPOINT = False

# Small values so the validation split works on the tiny sample corpus.
BLOCK_SIZE = 8
TRAIN_RATIO = 0.8


def load_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(
            f"Training data not found: {path}"
        )

    return path.read_text(encoding="utf-8")


def build_datasets(
    text: str,
    tokenizer: CharacterTokenizer,
    model_config: NOVAConfig,
) -> tuple[LanguageModelDataset, LanguageModelDataset]:
    tokens = tokenizer.encode(text)

    train_tokens, val_tokens = train_val_split(
        tokens,
        train_ratio=TRAIN_RATIO,
    )

    block_size = model_config.block_size

    if len(train_tokens) <= block_size or len(val_tokens) <= block_size:
        raise SystemExit(
            f"Split too small: train={len(train_tokens)}, "
            f"val={len(val_tokens)}, block_size={block_size}. "
            "Use a longer data/raw/tiny.txt, a smaller BLOCK_SIZE, "
            "or a lower TRAIN_RATIO."
        )

    train_dataset = LanguageModelDataset(
        train_tokens,
        block_size=block_size,
    )

    val_dataset = LanguageModelDataset(
        val_tokens,
        block_size=block_size,
    )

    return train_dataset, val_dataset


def main() -> None:
    set_seed(SEED)

    print("Loading training data...")

    raw_text = load_text(DATA_PATH)
    text = prepare_corpus(raw_text)

    print(f"Raw characters: {len(raw_text)}")
    print(f"Prepared characters: {len(text)}")

    training_config = TrainingConfig(
        max_steps=300,
        batch_size=2,
        learning_rate=3e-3,
        log_interval=25,
        gradient_clip=1.0,
        eval_batches=4,
        checkpoint_interval=100,
    )

    start_step = 0

    if RESUME_FROM_CHECKPOINT:
        print()
        print("Loading checkpoint...")

        model, optimizer, metadata, tokenizer = load_checkpoint(
            CHECKPOINT_PATH,
        )

        print(f"Resuming from step: {metadata['step']}")
        print(f"Previous train loss: {metadata['train_loss']:.4f}")
        print(f"Previous val loss: {metadata['val_loss']:.4f}")

        model_config = model.config

        if model_config.block_size != BLOCK_SIZE:
            raise ValueError(
                "Checkpoint block_size does not match "
                f"BLOCK_SIZE={BLOCK_SIZE}"
            )

        start_step = metadata["step"]

    else:
        tokenizer = CharacterTokenizer(text)

        print(f"Vocabulary size: {tokenizer.vocab_size}")

        model_config = NOVAConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=BLOCK_SIZE,
            embedding_dim=16,
            num_heads=4,
            num_layers=2,
            dropout=0.0,
        )

        model = NOVALM(model_config)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=training_config.learning_rate,
        )

    train_dataset, val_dataset = build_datasets(
        text=text,
        tokenizer=tokenizer,
        model_config=model_config,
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

    print()
    print("Starting training...")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Max steps: {training_config.max_steps}")
    print(f"Batch size: {training_config.batch_size}")
    print(f"Checkpoint interval: {training_config.checkpoint_interval}")

    if start_step > 0:
        print(f"Starting from step: {start_step}")

    print()

    trainer.train(
        start_step=start_step,
    )

    print()
    print("Training complete.")
    print(f"Checkpoint saved to: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()