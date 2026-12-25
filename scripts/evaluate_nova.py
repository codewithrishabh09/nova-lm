import argparse
from pathlib import Path

import torch

from nova.data.corpus import prepare_corpus
from nova.data.language_dataset import LanguageModelDataset
from nova.data.split import train_val_split
from nova.training.checkpoint import load_checkpoint
from nova.training.evaluation import perplexity_from_loss
from nova.training.trainer import Trainer, TrainingConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "nova-lm.pt"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tiny.txt"
)

BLOCK_SIZE = 8
TRAIN_RATIO = 0.8
BATCH_SIZE = 2
EVAL_BATCHES = 4


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained NOVA-LM checkpoint"
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_PATH,
        help="Path to NOVA-LM checkpoint",
    )

    parser.add_argument(
        "--eval-batches",
        type=int,
        default=EVAL_BATCHES,
        help="Number of batches used for evaluation",
    )

    args = parser.parse_args()

    if args.eval_batches <= 0:
        raise ValueError(
            "eval-batches must be > 0"
        )

    model, optimizer, metadata, tokenizer = (
        load_checkpoint(
            args.checkpoint
        )
    )

    raw_text = DATA_PATH.read_text(
        encoding="utf-8"
    )

    prepared_text = prepare_corpus(
        raw_text
    )

    tokens = torch.tensor(
        tokenizer.encode(prepared_text),
        dtype=torch.long,
    )

    train_tokens, val_tokens = (
        train_val_split(
            tokens,
            train_ratio=TRAIN_RATIO,
        )
    )

    train_dataset = LanguageModelDataset(
        train_tokens,
        block_size=BLOCK_SIZE,
    )

    val_dataset = LanguageModelDataset(
        val_tokens,
        block_size=BLOCK_SIZE,
    )

    config = TrainingConfig(
        max_steps=max(
            metadata["step"],
            1,
        ),
        batch_size=BATCH_SIZE,
        eval_batches=args.eval_batches,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        config=config,
    )

    train_loss = trainer.evaluate_dataset(
        train_dataset,
        args.eval_batches,
    )

    val_loss = trainer.evaluate_dataset(
        val_dataset,
        args.eval_batches,
    )

    train_perplexity = perplexity_from_loss(
        train_loss
    )

    val_perplexity = perplexity_from_loss(
        val_loss
    )

    print()
    print("NOVA-LM Evaluation")
    print("==================")
    print()
    print(
        f"Checkpoint: {args.checkpoint}"
    )
    print(
        f"Checkpoint step: {metadata['step']}"
    )
    print()
    print("Train")
    print("-----")
    print(
        f"Loss:       {train_loss:.4f}"
    )
    print(
        f"Perplexity: {train_perplexity:.4f}"
    )
    print()
    print("Validation")
    print("----------")
    print(
        f"Loss:       {val_loss:.4f}"
    )
    print(
        f"Perplexity: {val_perplexity:.4f}"
    )


if __name__ == "__main__":
    main()