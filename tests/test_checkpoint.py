from pathlib import Path

import pytest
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


def assert_optimizer_states_equal(
    first: torch.optim.Optimizer,
    second: torch.optim.Optimizer,
) -> None:
    """
    Compare two optimizers tensor by tensor.

    Plain `==` on state_dict() fails because the state contains tensors.
    """
    first_state = first.state_dict()
    second_state = second.state_dict()

    # Hyperparameters (lr, betas, weight_decay, ...) and parameter ids.
    assert first_state["param_groups"] == second_state["param_groups"]

    # Per-parameter state (step, exp_avg, exp_avg_sq).
    assert first_state["state"].keys() == second_state["state"].keys()

    for param_id, first_param_state in first_state["state"].items():
        second_param_state = second_state["state"][param_id]

        assert first_param_state.keys() == second_param_state.keys()

        for key, first_value in first_param_state.items():
            second_value = second_param_state[key]

            if isinstance(first_value, torch.Tensor):
                assert torch.equal(first_value, second_value)
            else:
                assert first_value == second_value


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

    with pytest.raises(FileNotFoundError):
        load_checkpoint(missing_path)


def test_checkpoint_metadata_contains_training_state(
    tmp_path: Path,
) -> None:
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
        step=75,
        train_loss=1.75,
        val_loss=1.90,
        tokenizer=tokenizer,
    )

    loaded_model, loaded_optimizer, metadata, loaded_tokenizer = (
        load_checkpoint(checkpoint_path)
    )

    assert isinstance(loaded_model, NOVALM)
    assert isinstance(loaded_optimizer, torch.optim.AdamW)

    assert metadata["step"] == 75
    assert metadata["train_loss"] == 1.75
    assert metadata["val_loss"] == 1.90

    assert loaded_tokenizer.encode("hello world") == (
        tokenizer.encode("hello world")
    )


def test_optimizer_state_is_restored(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)

    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    tokenizer = create_tokenizer()

    inputs = torch.randint(
        0,
        11,
        (2, 16),
    )

    targets = torch.randint(
        0,
        11,
        (2, 16),
    )

    _, loss = model(
        inputs,
        targets,
    )

    assert loss is not None

    # One optimizer step so the state (exp_avg, exp_avg_sq, step) is populated.
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    checkpoint_path = (
        tmp_path / "nova-test.pt"
    )

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=20,
        train_loss=2.0,
        val_loss=2.1,
        tokenizer=tokenizer,
    )

    _, loaded_optimizer, _, _ = load_checkpoint(
        checkpoint_path,
    )

    assert len(optimizer.state_dict()["state"]) > 0

    assert_optimizer_states_equal(
        optimizer,
        loaded_optimizer,
    )