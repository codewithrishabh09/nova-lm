from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from nova.data.batching import sample_batch
from nova.data.language_dataset import LanguageModelDataset
from nova.training.checkpoint import save_checkpoint
from nova.training.early_stopping import EarlyStopping
from nova.training.evaluate import average_loss, estimate_loss
from nova.tokenizer.character import CharacterTokenizer


@dataclass
class TrainingConfig:
    max_steps: int = 300
    batch_size: int = 2
    learning_rate: float = 3e-3
    log_interval: int = 25
    gradient_clip: float = 1.0
    eval_batches: int = 4
    checkpoint_interval: int = 100
    early_stopping_patience: int = 0

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError("max_steps must be > 0")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")

        if self.log_interval <= 0:
            raise ValueError("log_interval must be > 0")

        if self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be > 0")

        if self.eval_batches <= 0:
            raise ValueError("eval_batches must be > 0")

        if self.checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be > 0")

        if self.early_stopping_patience < 0:
            raise ValueError(
                "early_stopping_patience must be >= 0"
            )


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_dataset: LanguageModelDataset,
        val_dataset: LanguageModelDataset,
        tokenizer: CharacterTokenizer,
        config: TrainingConfig,
        checkpoint_path: str | Path,
        best_checkpoint_path: str | Path | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.tokenizer = tokenizer
        self.config = config

        self.checkpoint_path = Path(checkpoint_path)

        if best_checkpoint_path is None:
            self.best_checkpoint_path = (
                self.checkpoint_path.with_name(
                    f"{self.checkpoint_path.stem}-best"
                    f"{self.checkpoint_path.suffix}"
                )
            )
        else:
            self.best_checkpoint_path = Path(
                best_checkpoint_path
            )

        self.early_stopping = EarlyStopping(
            patience=config.early_stopping_patience
        )

    def get_batch(
        self,
        dataset: LanguageModelDataset,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample one random batch from a dataset."""

        return sample_batch(
            tokens=dataset.tokens,
            block_size=dataset.block_size,
            batch_size=self.config.batch_size,
        )

    def train_step(self) -> float:
        """Run one optimization step."""

        self.model.train()

        inputs, targets = self.get_batch(self.train_dataset)

        _, loss = self.model(inputs, targets)

        if loss is None:
            raise RuntimeError("Model did not return a loss")

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.gradient_clip,
        )

        self.optimizer.step()

        return loss.item()

    def evaluate_dataset(
        self,
        dataset: LanguageModelDataset,
    ) -> float:
        """Estimate loss over multiple random batches."""

        losses: list[float] = []

        for _ in range(self.config.eval_batches):
            inputs, targets = self.get_batch(dataset)

            loss = estimate_loss(
                self.model,
                inputs,
                targets,
            )

            losses.append(loss)

        return average_loss(losses)

    def evaluate(self) -> tuple[float, float]:
        """Evaluate training and validation datasets."""

        train_loss = self.evaluate_dataset(
            self.train_dataset
        )

        val_loss = self.evaluate_dataset(
            self.val_dataset
        )

        return train_loss, val_loss

    def save(
        self,
        path: str | Path | None = None,
        step: int | None = None,
        train_loss: float | None = None,
        val_loss: float | None = None,
    ) -> None:
        """Save the current training state."""

        if path is None:
            path = self.checkpoint_path

        if step is None:
            raise ValueError("step must be provided")

        if train_loss is None:
            raise ValueError("train_loss must be provided")

        if val_loss is None:
            raise ValueError("val_loss must be provided")

        save_checkpoint(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            step=step,
            train_loss=train_loss,
            val_loss=val_loss,
            tokenizer=self.tokenizer,
            best_val_loss=self.early_stopping.best_val_loss,
            bad_evaluations=self.early_stopping.bad_evaluations,
        )

    def _process_evaluation(
        self,
        step: int,
        train_loss: float,
        val_loss: float,
    ) -> bool:
        """Process validation loss and save a new best checkpoint."""

        improved = self.early_stopping.update(val_loss)

        if improved:
            self.save(
                path=self.best_checkpoint_path,
                step=step,
                train_loss=train_loss,
                val_loss=val_loss,
            )

            print(
                f"Best checkpoint saved at step {step} "
                f"(val_loss={val_loss:.4f})"
            )

        return improved

    def train(
        self,
        start_step: int = 0,
        best_val_loss: float | None = None,
        bad_evaluations: int = 0,
    ) -> int:
        """Train the model and return the final completed step."""

        if start_step < 0:
            raise ValueError("start_step must be >= 0")

        if start_step >= self.config.max_steps:
            print(
                "Training already reached max_steps; "
                "nothing to do."
            )
            return start_step

        self.early_stopping = EarlyStopping(
            patience=self.config.early_stopping_patience,
            best_val_loss=best_val_loss,
            bad_evaluations=bad_evaluations,
        )

        completed_step = start_step
        last_evaluated_step: int | None = None
        last_train_loss: float | None = None
        last_val_loss: float | None = None

        for step in range(
            start_step + 1,
            self.config.max_steps + 1,
        ):
            train_loss = self.train_step()
            completed_step = step

            if (
                step % self.config.log_interval == 0
                or step == self.config.max_steps
            ):
                train_eval_loss, val_loss = self.evaluate()

                last_train_loss = train_eval_loss
                last_val_loss = val_loss
                last_evaluated_step = step

                self._process_evaluation(
                    step=step,
                    train_loss=train_eval_loss,
                    val_loss=val_loss,
                )

                print(
                    f"step={step} "
                    f"train_loss={train_eval_loss:.4f} "
                    f"val_loss={val_loss:.4f}"
                )

                if step % self.config.checkpoint_interval == 0:
                    self.save(
                        path=self.checkpoint_path,
                        step=step,
                        train_loss=train_eval_loss,
                        val_loss=val_loss,
                    )

                if self.early_stopping.should_stop:
                    print(
                        "Early stopping triggered at "
                        f"step {step}. "
                        f"Best val_loss="
                        f"{self.early_stopping.best_val_loss:.4f}"
                    )
                    break

        if (
            last_evaluated_step != completed_step
            or last_train_loss is None
            or last_val_loss is None
        ):
            last_train_loss, last_val_loss = self.evaluate()

            last_evaluated_step = completed_step

            self._process_evaluation(
                step=completed_step,
                train_loss=last_train_loss,
                val_loss=last_val_loss,
            )

        self.save(
            path=self.checkpoint_path,
            step=completed_step,
            train_loss=last_train_loss,
            val_loss=last_val_loss,
        )

        print(
            f"Training finished at step {completed_step}. "
            f"Best val_loss="
            f"{self.early_stopping.best_val_loss:.4f}"
        )

        return completed_step