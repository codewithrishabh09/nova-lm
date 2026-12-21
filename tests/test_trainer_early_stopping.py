from pathlib import Path

import torch

from nova.training.trainer import Trainer, TrainingConfig


def create_trainer(
    tmp_path: Path,
    patience: int,
) -> Trainer:
    config = TrainingConfig(
        max_steps=10,
        batch_size=1,
        learning_rate=3e-3,
        log_interval=1,
        gradient_clip=1.0,
        eval_batches=1,
        checkpoint_interval=100,
        early_stopping_patience=patience,
    )

    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW(
        [parameter],
        lr=config.learning_rate,
    )

    return Trainer(
        model=None,
        optimizer=optimizer,
        train_dataset=None,
        val_dataset=None,
        tokenizer=None,
        config=config,
        checkpoint_path=tmp_path / "latest.pt",
        best_checkpoint_path=tmp_path / "best.pt",
    )


def test_training_stops_after_patience_is_exhausted(
    tmp_path: Path,
) -> None:
    trainer = create_trainer(
        tmp_path,
        patience=2,
    )

    validation_losses = iter(
        [
            1.0,
            1.1,
            1.2,
            1.3,
        ]
    )

    saved_checkpoints: list[dict] = []

    trainer.train_step = lambda: 0.5
    trainer.evaluate = lambda: (
        0.5,
        next(validation_losses),
    )

    trainer.save = lambda **kwargs: saved_checkpoints.append(
        kwargs
    )

    completed_step = trainer.train()

    assert completed_step == 3
    assert trainer.early_stopping.best_val_loss == 1.0
    assert trainer.early_stopping.bad_evaluations == 2

    best_saves = [
        item
        for item in saved_checkpoints
        if item["path"] == tmp_path / "best.pt"
    ]

    latest_saves = [
        item
        for item in saved_checkpoints
        if item["path"] == tmp_path / "latest.pt"
    ]

    assert len(best_saves) == 1
    assert best_saves[0]["step"] == 1

    assert len(latest_saves) == 1
    assert latest_saves[0]["step"] == 3


def test_best_checkpoint_updates_after_improvement(
    tmp_path: Path,
) -> None:
    trainer = create_trainer(
        tmp_path,
        patience=6,
    )

    validation_losses = iter(
        [
            1.0,
            0.9,
            0.95,
            0.8,
            0.85,
            0.82,
            0.83,
            0.84,
            0.86,
            0.7,
        ]
    )

    saved_checkpoints: list[dict] = []

    trainer.train_step = lambda: 0.5
    trainer.evaluate = lambda: (
        0.5,
        next(validation_losses),
    )

    trainer.save = lambda **kwargs: saved_checkpoints.append(
        kwargs
    )

    completed_step = trainer.train()

    assert completed_step == 10
    assert trainer.early_stopping.best_val_loss == 0.7

    best_saves = [
        item
        for item in saved_checkpoints
        if item["path"] == tmp_path / "best.pt"
    ]

    assert len(best_saves) == 4

    assert [item["step"] for item in best_saves] == [
        1,
        2,
        4,
        10,
    ]

    assert all(
        item["path"] == tmp_path / "best.pt"
        for item in best_saves
    )


def test_resume_restores_early_stopping_state(
    tmp_path: Path,
) -> None:
    trainer = create_trainer(
        tmp_path,
        patience=3,
    )

    validation_losses = iter(
        [
            1.1,
            1.2,
            1.3,
        ]
    )

    trainer.train_step = lambda: 0.5
    trainer.evaluate = lambda: (
        0.5,
        next(validation_losses),
    )
    trainer.save = lambda **kwargs: None

    completed_step = trainer.train(
        start_step=2,
        best_val_loss=1.0,
        bad_evaluations=1,
    )

    assert completed_step == 4
    assert trainer.early_stopping.best_val_loss == 1.0
    assert trainer.early_stopping.bad_evaluations == 3
