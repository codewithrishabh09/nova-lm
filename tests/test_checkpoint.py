from pathlib import Path

import torch

from nova.config import NOVAConfig
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer
from nova.training.checkpoint import (
    load_checkpoint,
    save_checkpoint,
)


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


def create_tokenizer() -> CharacterTokenizer:
    return CharacterTokenizer(
        "hello world"
    )


def test_save_checkpoint(tmp_path: Path) -> None:
    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    tokenizer = create_tokenizer()

    checkpoint_path = (
        tmp_path / "nova-test.pt"
    )

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=100,
        train_loss=1.25,
        val_loss=1.50,
        tokenizer=tokenizer,
    )

    assert checkpoint_path.exists()
    assert checkpoint_path.stat().st_size > 0


def test_load_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(42)

    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    tokenizer = create_tokenizer()

    checkpoint_path = (
        tmp_path / "nova-test.pt"
    )

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=100,
        train_loss=1.25,
        val_loss=1.50,
        tokenizer=tokenizer,
    )

    (
        loaded_model,
        loaded_optimizer,
        metadata,
        loaded_tokenizer,
    ) = load_checkpoint(checkpoint_path)

    assert isinstance(
        loaded_model,
        NOVALM,
    )

    assert isinstance(
        loaded_optimizer,
        torch.optim.AdamW,
    )

    assert isinstance(
        loaded_tokenizer,
        CharacterTokenizer,
    )

    assert metadata["step"] == 100
    assert metadata["train_loss"] == 1.25
    assert metadata["val_loss"] == 1.50


def test_loaded_model_has_same_parameters(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)

    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    tokenizer = create_tokenizer()

    checkpoint_path = (
        tmp_path / "nova-test.pt"
    )

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=50,
        train_loss=2.0,
        val_loss=2.1,
        tokenizer=tokenizer,
    )

    loaded_model, _, _, _ = load_checkpoint(
        checkpoint_path
    )

    for original, loaded in zip(
        model.parameters(),
        loaded_model.parameters(),
    ):
        assert torch.equal(
            original,
            loaded,
        )


def test_loaded_tokenizer_matches(
    tmp_path: Path,
) -> None:
    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
    )

    tokenizer = create_tokenizer()

    checkpoint_path = (
        tmp_path / "nova-test.pt"
    )

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=10,
        train_loss=2.0,
        val_loss=2.1,
        tokenizer=tokenizer,
    )

    _, _, _, loaded_tokenizer = load_checkpoint(
        checkpoint_path
    )

    text = "hello world"

    assert loaded_tokenizer.encode(text) == (
        tokenizer.encode(text)
    )


def test_missing_checkpoint_fails(
    tmp_path: Path,
) -> None:
    missing_path = (
        tmp_path / "missing.pt"
    )

    try:
        load_checkpoint(missing_path)
        assert False
    except FileNotFoundError:
        assert True