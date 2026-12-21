from pathlib import Path
from typing import Any

import torch

from nova.config import NOVAConfig
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer


def save_checkpoint(
    path: str | Path,
    model: NOVALM,
    optimizer: torch.optim.Optimizer,
    step: int,
    train_loss: float,
    val_loss: float,
    tokenizer: CharacterTokenizer,
    best_val_loss: float | None = None,
    bad_evaluations: int = 0,
    scheduler_state_dict: dict[str, Any] | None = None,
) -> None:
    """Save complete NOVA-LM training state."""

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if best_val_loss is None:
        best_val_loss = val_loss

    checkpoint = {
        "step": step,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
        "bad_evaluations": bad_evaluations,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler_state_dict,
        "config": {
            "vocab_size": model.config.vocab_size,
            "block_size": model.config.block_size,
            "embedding_dim": model.config.embedding_dim,
            "num_heads": model.config.num_heads,
            "num_layers": model.config.num_layers,
            "dropout": model.config.dropout,
        },
        "tokenizer": tokenizer.to_dict(),
    }

    torch.save(checkpoint, checkpoint_path)


def load_checkpoint(
    path: str | Path,
) -> tuple[
    NOVALM,
    torch.optim.Optimizer,
    dict[str, Any],
    CharacterTokenizer,
]:
    """Load a NOVA-LM checkpoint."""

    checkpoint_path = Path(path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    config_data = checkpoint["config"]

    config = NOVAConfig(
        vocab_size=config_data["vocab_size"],
        block_size=config_data["block_size"],
        embedding_dim=config_data["embedding_dim"],
        num_heads=config_data["num_heads"],
        num_layers=config_data["num_layers"],
        dropout=config_data["dropout"],
    )

    model = NOVALM(config)
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer = torch.optim.AdamW(
        model.parameters()
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    metadata = {
        "step": checkpoint["step"],
        "train_loss": checkpoint["train_loss"],
        "val_loss": checkpoint["val_loss"],
        "best_val_loss": checkpoint.get(
            "best_val_loss",
            checkpoint["val_loss"],
        ),
        "bad_evaluations": checkpoint.get(
            "bad_evaluations",
            0,
        ),
        "scheduler_state_dict": checkpoint.get(
            "scheduler_state_dict"
        ),
    }

    tokenizer = CharacterTokenizer.from_dict(
        checkpoint["tokenizer"]
    )

    return (
        model,
        optimizer,
        metadata,
        tokenizer,
    )