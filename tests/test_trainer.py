import torch
import pytest

from nova.config import NOVAConfig
from nova.data.language_dataset import LanguageModelDataset
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer
from nova.training.trainer import (
    Trainer,
    TrainingConfig,
)


TEXT = "hello world hello machine learning"


def create_training_components():
    tokenizer = CharacterTokenizer(TEXT)

    # LanguageModelDataset expects a plain list of ints.
    token_ids = tokenizer.encode(TEXT)

    dataset = LanguageModelDataset(
        token_ids=token_ids,
        block_size=8,
    )

    model_config = NOVAConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=8,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    model = NOVALM(model_config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    training_config = TrainingConfig(
        max_steps=2,
        batch_size=2,
        learning_rate=3e-3,
        log_interval=1,
        gradient_clip=1.0,
        scheduler_warmup_steps=1,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_dataset=dataset,
        val_dataset=dataset,
        tokenizer=tokenizer,
        config=training_config,
        checkpoint_path="checkpoints/test.pt",
    )

    return trainer


def test_training_config_defaults() -> None:
    config = TrainingConfig()

    assert config.max_steps == 300
    assert config.batch_size == 2
    assert config.gradient_clip == 1.0


def test_invalid_training_config() -> None:
    with pytest.raises(ValueError):
        TrainingConfig(max_steps=0)

    with pytest.raises(ValueError):
        TrainingConfig(batch_size=0)

    with pytest.raises(ValueError):
        TrainingConfig(
            learning_rate=0
        )

    with pytest.raises(ValueError):
        TrainingConfig(
            gradient_clip=0
        )


def test_get_batch() -> None:
    trainer = create_training_components()

    inputs, targets = trainer.get_batch(
        trainer.train_dataset,
    )

    assert inputs.shape == (2, 8)
    assert targets.shape == (2, 8)


def test_train_step() -> None:
    torch.manual_seed(42)

    trainer = create_training_components()

    loss = trainer.train_step()

    assert isinstance(loss, float)
    assert torch.isfinite(
        torch.tensor(loss)
    )


def test_evaluate() -> None:
    trainer = create_training_components()

    train_loss, val_loss = trainer.evaluate()

    assert isinstance(train_loss, float)
    assert isinstance(val_loss, float)

    assert torch.isfinite(
        torch.tensor(train_loss)
    )

    assert torch.isfinite(
        torch.tensor(val_loss)
    )
