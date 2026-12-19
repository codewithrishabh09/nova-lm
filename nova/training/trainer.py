from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from nova.data.batching import sample_batch
from nova.data.language_dataset import LanguageModelDataset
from nova.tokenizer.character import CharacterTokenizer
from nova.training.checkpoint import save_checkpoint
from nova.training.evaluate import estimate_loss


@dataclass(frozen=True)
class TrainingConfig:
    max_steps: int = 300
    batch_size: int = 2
    learning_rate: float = 3e-3
    log_interval: int = 25
    gradient_clip: float = 1.0

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        if self.log_interval <= 0:
            raise ValueError("log_interval must be positive")

        if self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive")


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_dataset: LanguageModelDataset,
        val_dataset: LanguageModelDataset,
        tokenizer: CharacterTokenizer,
        config: TrainingConfig,
        checkpoint_path: Path,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.tokenizer = tokenizer
        self.config = config
        self.checkpoint_path = checkpoint_path

    @staticmethod
    def get_batch(
        dataset: LanguageModelDataset,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample a batch using vectorized tensor indexing.

        Instead of iterating over dataset indices in Python,
        the complete batch is created with tensor operations.
        """
        return sample_batch(
            tokens=dataset.tokens,
            block_size=dataset.block_size,
            batch_size=batch_size,
        )

    def train_step(self) -> float:
        self.model.train()

        inputs, targets = self.get_batch(
            self.train_dataset,
            self.config.batch_size,
        )

        _, loss = self.model(
            inputs,
            targets,
        )

        if loss is None:
            raise RuntimeError("Model did not return a training loss")

        self.optimizer.zero_grad(set_to_none=True)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.gradient_clip,
        )

        self.optimizer.step()

        return loss.item()

    def evaluate(self) -> tuple[float, float]:
        train_inputs, train_targets = self.get_batch(
            self.train_dataset,
            self.config.batch_size,
        )

        val_inputs, val_targets = self.get_batch(
            self.val_dataset,
            self.config.batch_size,
        )

        train_loss = estimate_loss(
            self.model,
            train_inputs,
            train_targets,
        )

        val_loss = estimate_loss(
            self.model,
            val_inputs,
            val_targets,
        )

        return train_loss, val_loss

    def save(
        self,
        step: int,
        train_loss: float,
        val_loss: float,
    ) -> None:
        save_checkpoint(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            step=step,
            train_loss=train_loss,
            val_loss=val_loss,
            tokenizer=self.tokenizer,
        )

    def train(self) -> None:
        for step in range(1, self.config.max_steps + 1):
            loss = self.train_step()

            if step % self.config.log_interval == 0:
                train_loss, val_loss = self.evaluate()

                print(
                    f"step {step:04d} | "
                    f"train loss {train_loss:.4f} | "
                    f"val loss {val_loss:.4f}"
                )

        train_loss, val_loss = self.evaluate()

        self.save(
            step=self.config.max_steps,
            train_loss=train_loss,
            val_loss=val_loss,
        )