from pathlib import Path

import torch

from nova.config import NOVAConfig
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer
from nova.training.checkpoint import (
    load_checkpoint,
    save_checkpoint,
)
from nova.training.scheduler import LearningRateScheduler


def create_model() -> NOVALM:
    config = NOVAConfig(
        vocab_size=11,
        block_size=16,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    return NOVALM(config)


def test_scheduler_state_is_saved_and_loaded(
    tmp_path: Path,
) -> None:
    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    scheduler = LearningRateScheduler(
        optimizer=optimizer,
        max_steps=100,
        warmup_steps=10,
        min_learning_rate=3e-4,
    )

    scheduler.step(40)

    tokenizer = CharacterTokenizer(
        "hello world"
    )

    checkpoint_path = (
        tmp_path / "scheduler.pt"
    )

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=40,
        train_loss=1.0,
        val_loss=1.1,
        tokenizer=tokenizer,
        scheduler_state_dict=(
            scheduler.state_dict()
        ),
    )

    _, _, metadata, _ = load_checkpoint(
        checkpoint_path
    )

    scheduler_state = metadata[
        "scheduler_state_dict"
    ]

    assert scheduler_state is not None
    assert scheduler_state["last_step"] == 40
    assert scheduler_state["max_steps"] == 100
    assert scheduler_state["warmup_steps"] == 10