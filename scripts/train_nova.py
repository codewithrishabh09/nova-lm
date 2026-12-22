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


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tiny.txt"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "nova-lm.pt"
)

BEST_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "nova-lm-best.pt"
)

HISTORY_PATH = (
    PROJECT_ROOT
    / "training"
    / "nova-lm-history.json"
)

SEED = 42

RESUME_FROM_CHECKPOINT = False

BLOCK_SIZE = 8
TRAIN_RATIO = 0.8

EARLY_STOPPING_PATIENCE = 3

SCHEDULER_WARMUP_STEPS = 10
MIN_LEARNING_RATE = 3e-4


def main() -> None:
    torch.manual_seed(SEED)

    raw_text = DATA_PATH.read_text(
        encoding="utf-8"
    )

    prepared_text = prepare_corpus(
        raw_text
    )

    start_step = 0
    best_val_loss = None
    bad_evaluations = 0
    scheduler_state_dict = None

    training_config = TrainingConfig(
        max_steps=300,
        batch_size=2,
        learning_rate=3e-3,
        log_interval=25,
        gradient_clip=1.0,
        eval_batches=4,
        checkpoint_interval=100,
        early_stopping_patience=(
            EARLY_STOPPING_PATIENCE
        ),
        scheduler_warmup_steps=(
            SCHEDULER_WARMUP_STEPS
        ),
        min_learning_rate=(
            MIN_LEARNING_RATE
        ),
    )

    if RESUME_FROM_CHECKPOINT:
        (
            model,
            optimizer,
            metadata,
            tokenizer,
        ) = load_checkpoint(
            CHECKPOINT_PATH
        )

        start_step = metadata["step"]
        best_val_loss = metadata[
            "best_val_loss"
        ]
        bad_evaluations = metadata[
            "bad_evaluations"
        ]
        scheduler_state_dict = metadata[
            "scheduler_state_dict"
        ]

        print(
            f"Resuming from step {start_step}"
        )

        print(
            f"Previous train_loss="
            f"{metadata['train_loss']:.4f}"
        )

        print(
            f"Previous val_loss="
            f"{metadata['val_loss']:.4f}"
        )

        print(
            f"Best val_loss="
            f"{best_val_loss:.4f}"
        )

        print(
            f"Bad evaluations="
            f"{bad_evaluations}"
        )

        if scheduler_state_dict is not None:
            print(
                "Learning-rate scheduler state "
                "restored."
            )

        if model.config.block_size != BLOCK_SIZE:
            raise ValueError(
                "Checkpoint block_size does not "
                f"match BLOCK_SIZE={BLOCK_SIZE}"
            )

    else:
        tokenizer = CharacterTokenizer(
            prepared_text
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
            lr=training_config.learning_rate,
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

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        config=training_config,
        checkpoint_path=CHECKPOINT_PATH,
        best_checkpoint_path=(
            BEST_CHECKPOINT_PATH
        ),
        history_path=HISTORY_PATH,
        load_history=RESUME_FROM_CHECKPOINT,
    )

    trainer.train(
        start_step=start_step,
        best_val_loss=best_val_loss,
        bad_evaluations=bad_evaluations,
        scheduler_state_dict=(
            scheduler_state_dict
        ),
    )


if __name__ == "__main__":
    main()