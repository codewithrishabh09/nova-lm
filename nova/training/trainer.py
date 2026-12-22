from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from nova.data.batching import sample_batch
from nova.data.language_dataset import LanguageModelDataset
from nova.training.checkpoint import save_checkpoint
from nova.training.early_stopping import EarlyStopping
from nova.training.evaluate import average_loss, estimate_loss
from nova.training.metrics import TrainingHistory
from nova.training.scheduler import LearningRateScheduler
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
    scheduler_warmup_steps: int = 10
    min_learning_rate: float = 3e-4

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError(
                "max_steps must be > 0"
            )

        if self.batch_size <= 0:
            raise ValueError(
                "batch_size must be > 0"
            )

        if self.learning_rate <= 0:
            raise ValueError(
                "learning_rate must be > 0"
            )

        if self.log_interval <= 0:
            raise ValueError(
                "log_interval must be > 0"
            )

        if self.gradient_clip <= 0:
            raise ValueError(
                "gradient_clip must be > 0"
            )

        if self.eval_batches <= 0:
            raise ValueError(
                "eval_batches must be > 0"
            )

        if self.checkpoint_interval <= 0:
            raise ValueError(
                "checkpoint_interval must be > 0"
            )

        if self.early_stopping_patience < 0:
            raise ValueError(
                "early_stopping_patience must be >= 0"
            )

        if self.scheduler_warmup_steps < 0:
            raise ValueError(
                "scheduler_warmup_steps must be >= 0"
            )

        if self.scheduler_warmup_steps > self.max_steps:
            raise ValueError(
                "scheduler_warmup_steps must be <= max_steps"
            )

        if self.min_learning_rate < 0:
            raise ValueError(
                "min_learning_rate must be >= 0"
            )

        if self.min_learning_rate > self.learning_rate:
            raise ValueError(
                "min_learning_rate must be <= learning_rate"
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
        history_path: str | Path | None = None,
        load_history: bool = False,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.tokenizer = tokenizer
        self.config = config

        self.checkpoint_path = Path(
            checkpoint_path
        )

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

        self.history_path = (
            None
            if history_path is None
            else Path(history_path)
        )

        if (
            load_history
            and self.history_path is not None
        ):
            self.history = TrainingHistory.load(
                self.history_path
            )
        else:
            self.history = TrainingHistory()

        self.early_stopping = EarlyStopping(
            patience=config.early_stopping_patience
        )

        self.scheduler = LearningRateScheduler(
            optimizer=self.optimizer,
            max_steps=config.max_steps,
            warmup_steps=config.scheduler_warmup_steps,
            min_learning_rate=config.min_learning_rate,
        )

    def get_batch(
        self,
        dataset: LanguageModelDataset,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample one random batch."""

        return sample_batch(
            tokens=dataset.tokens,
            block_size=dataset.block_size,
            batch_size=self.config.batch_size,
        )

    def train_step(self) -> float:
        """Run one optimization step."""

        self.model.train()

        inputs, targets = self.get_batch(
            self.train_dataset
        )

        _, loss = self.model(
            inputs,
            targets,
        )

        if loss is None:
            raise RuntimeError(
                "Model did not return a loss"
            )

        self.optimizer.zero_grad(
            set_to_none=True
        )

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
        """Estimate loss over random batches."""

        losses: list[float] = []

        for _ in range(
            self.config.eval_batches
        ):
            inputs, targets = self.get_batch(
                dataset
            )

            loss = estimate_loss(
                self.model,
                inputs,
                targets,
            )

            losses.append(loss)

        return average_loss(losses)

    def evaluate(self) -> tuple[float, float]:
        """Evaluate train and validation datasets."""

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
        """Save current training state."""

        if path is None:
            path = self.checkpoint_path

        if step is None:
            raise ValueError(
                "step must be provided"
            )

        if train_loss is None:
            raise ValueError(
                "train_loss must be provided"
            )

        if val_loss is None:
            raise ValueError(
                "val_loss must be provided"
            )

        save_checkpoint(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            step=step,
            train_loss=train_loss,
            val_loss=val_loss,
            tokenizer=self.tokenizer,
            best_val_loss=(
                self.early_stopping.best_val_loss
            ),
            bad_evaluations=(
                self.early_stopping.bad_evaluations
            ),
            scheduler_state_dict=(
                self.scheduler.state_dict()
            ),
        )

    def _record_metrics(
        self,
        step: int,
        train_loss: float,
        val_loss: float,
    ) -> None:
        """Record and persist metrics for one evaluation."""

        current_lr = (
            self.scheduler.get_last_lr()[0]
        )

        self.history.add(
            step=step,
            train_loss=train_loss,
            val_loss=val_loss,
            learning_rate=current_lr,
        )

        if self.history_path is not None:
            self.history.save(
                self.history_path
            )

    def _process_evaluation(
        self,
        step: int,
        train_loss: float,
        val_loss: float,
    ) -> bool:
        """Process validation loss and save best model."""

        self._record_metrics(
            step=step,
            train_loss=train_loss,
            val_loss=val_loss,
        )

        improved = self.early_stopping.update(
            val_loss
        )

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

    def _print_training_summary(self) -> None:
        """Print the final metrics summary."""

        summary = self.history.summary()

        print()
        print("Training summary")
        print(
            f"evaluations="
            f"{summary['total_evaluations']}"
        )

        if summary["best_val_loss"] is not None:
            print(
                f"best_val_loss="
                f"{summary['best_val_loss']:.4f}"
            )
            print(
                f"best_step="
                f"{summary['best_step']}"
            )

        if summary["latest_step"] is not None:
            print(
                f"latest_step="
                f"{summary['latest_step']}"
            )
            print(
                f"latest_train_loss="
                f"{summary['latest_train_loss']:.4f}"
            )
            print(
                f"latest_val_loss="
                f"{summary['latest_val_loss']:.4f}"
            )
            print(
                f"latest_learning_rate="
                f"{summary['latest_learning_rate']:.6f}"
            )

        if self.history_path is not None:
            print(
                f"history="
                f"{self.history_path}"
            )

    def train(
        self,
        start_step: int = 0,
        best_val_loss: float | None = None,
        bad_evaluations: int = 0,
        scheduler_state_dict: dict[str, Any] | None = None,
    ) -> int:
        """Train and return the final completed step."""

        if start_step < 0:
            raise ValueError(
                "start_step must be >= 0"
            )

        if start_step >= self.config.max_steps:
            print(
                "Training already reached max_steps; "
                "nothing to do."
            )

            self._print_training_summary()

            return start_step

        self.early_stopping = EarlyStopping(
            patience=self.config.early_stopping_patience,
            best_val_loss=best_val_loss,
            bad_evaluations=bad_evaluations,
        )

        if scheduler_state_dict is not None:
            self.scheduler.load_state_dict(
                scheduler_state_dict
            )
        else:
            self.scheduler.step(start_step)

        completed_step = start_step
        last_evaluated_step: int | None = None
        last_train_loss: float | None = None
        last_val_loss: float | None = None

        for step in range(
            start_step + 1,
            self.config.max_steps + 1,
        ):
            self.scheduler.step(step - 1)

            train_loss = self.train_step()

            self.scheduler.step(step)

            completed_step = step

            if (
                step % self.config.log_interval == 0
                or step == self.config.max_steps
            ):
                train_eval_loss, val_loss = (
                    self.evaluate()
                )

                last_train_loss = train_eval_loss
                last_val_loss = val_loss
                last_evaluated_step = step

                self._process_evaluation(
                    step=step,
                    train_loss=train_eval_loss,
                    val_loss=val_loss,
                )

                current_lr = (
                    self.scheduler.get_last_lr()[0]
                )

                print(
                    f"step={step} "
                    f"train_loss={train_eval_loss:.4f} "
                    f"val_loss={val_loss:.4f} "
                    f"lr={current_lr:.6f}"
                )

                if (
                    step
                    % self.config.checkpoint_interval
                    == 0
                ):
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
            last_train_loss, last_val_loss = (
                self.evaluate()
            )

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

        self._print_training_summary()

        return completed_step