from pathlib import Path
from typing import Any

import torch

from nova.data.batching import get_batch
from nova.data.language_dataset import LanguageModelDataset
from nova.training.checkpoint import save_checkpoint
from nova.training.early_stopping import EarlyStopping
from nova.training.metrics import TrainingHistory
from nova.training.scheduler import LearningRateScheduler
from nova.tokenizer.character import CharacterTokenizer


class TrainingConfig:
    """Configuration for NOVA-LM training."""

    def __init__(
        self,
        max_steps: int = 300,
        batch_size: int = 2,
        learning_rate: float = 3e-3,
        log_interval: int = 25,
        gradient_clip: float = 1.0,
        eval_batches: int = 4,
        checkpoint_interval: int = 100,
        early_stopping_patience: int = 0,
        scheduler_warmup_steps: int = 0,
        min_learning_rate: float = 0.0,
    ) -> None:
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.log_interval = log_interval
        self.gradient_clip = gradient_clip
        self.eval_batches = eval_batches
        self.checkpoint_interval = checkpoint_interval
        self.early_stopping_patience = (
            early_stopping_patience
        )
        self.scheduler_warmup_steps = (
            scheduler_warmup_steps
        )
        self.min_learning_rate = (
            min_learning_rate
        )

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
    """Train NOVA-LM with evaluation and checkpointing."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_dataset: LanguageModelDataset,
        val_dataset: LanguageModelDataset,
        tokenizer: CharacterTokenizer,
        config: TrainingConfig,
        checkpoint_path: str | Path | None = None,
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
        self.checkpoint_path = checkpoint_path
        self.best_checkpoint_path = (
            best_checkpoint_path
        )

        self.history_path = (
            Path(history_path)
            if history_path is not None
            else None
        )

        if load_history and self.history_path is not None:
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
        return get_batch(
            dataset,
            batch_size=self.config.batch_size,
        )

    def train_step(self) -> float:
        self.model.train()

        inputs, targets = self.get_batch(
            self.train_dataset
        )

        self.optimizer.zero_grad()

        _, loss = self.model(
            inputs,
            targets,
        )

        if loss is None:
            raise RuntimeError(
                "Training step did not produce a loss"
            )

        loss.backward()

        if self.config.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip,
            )

        self.optimizer.step()

        return float(loss.item())

    @torch.no_grad()
    def evaluate_dataset(
        self,
        dataset: LanguageModelDataset,
        batches: int,
        evaluation_seed: int | None = None,
    ) -> float:
        if batches <= 0:
            raise ValueError(
                "batches must be > 0"
            )

        if evaluation_seed is not None and evaluation_seed < 0:
            raise ValueError(
                "evaluation_seed must be >= 0"
            )

        self.model.eval()

        def run_evaluation() -> float:
            losses: list[float] = []

            for _ in range(batches):
                inputs, targets = self.get_batch(
                    dataset
                )

                _, loss = self.model(
                    inputs,
                    targets,
                )

                if loss is None:
                    raise RuntimeError(
                        "Evaluation did not produce a loss"
                    )

                losses.append(float(loss.item()))

            if not losses:
                raise RuntimeError(
                    "Evaluation produced no losses"
                )

            return sum(losses) / len(losses)

        if evaluation_seed is None:
            return run_evaluation()

        with torch.random.fork_rng():
            torch.manual_seed(evaluation_seed)
            return run_evaluation()

    def evaluate(
        self,
        evaluation_seed: int | None = None,
    ) -> tuple[float, float]:
        train_loss = self.evaluate_dataset(
            self.train_dataset,
            self.config.eval_batches,
            evaluation_seed=evaluation_seed,
        )

        val_loss = self.evaluate_dataset(
            self.val_dataset,
            self.config.eval_batches,
            evaluation_seed=evaluation_seed,
        )

        return train_loss, val_loss

    def save(
        self,
        path: str | Path,
        step: int,
        train_loss: float,
        val_loss: float,
    ) -> None:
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
        learning_rate = (
            self.scheduler.get_last_lr()[0]
        )

        self.history.add(
            step=step,
            train_loss=train_loss,
            val_loss=val_loss,
            learning_rate=learning_rate,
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
        self._record_metrics(
            step=step,
            train_loss=train_loss,
            val_loss=val_loss,
        )

        improved = self.early_stopping.update(
            val_loss
        )

        if (
            improved
            and self.best_checkpoint_path is not None
        ):
            self.save(
                path=self.best_checkpoint_path,
                step=step,
                train_loss=train_loss,
                val_loss=val_loss,
            )

        record = self.history.latest_record

        if record is not None:
            print(
                f"Step {step}: "
                f"train_loss={train_loss:.4f}, "
                f"val_loss={val_loss:.4f}, "
                f"val_ppl={record.val_perplexity:.4f}"
            )

        return self.early_stopping.should_stop

    def _print_training_summary(self) -> None:
        summary = self.history.summary()

        print("\nTraining Summary")
        print("----------------")
        print(
            f"Total evaluations: "
            f"{summary['total_evaluations']}"
        )

        if summary["best_val_loss"] is not None:
            print(
                f"Best val_loss: "
                f"{summary['best_val_loss']:.4f}"
            )

        if summary["best_step"] is not None:
            print(
                f"Best step: "
                f"{summary['best_step']}"
            )

        if (
            summary["best_val_perplexity"]
            is not None
        ):
            print(
                f"Best val_perplexity: "
                f"{summary['best_val_perplexity']:.4f}"
            )

        if summary["latest_step"] is not None:
            print(
                f"Latest step: "
                f"{summary['latest_step']}"
            )

        if (
            summary["latest_train_loss"]
            is not None
        ):
            print(
                f"Latest train_loss: "
                f"{summary['latest_train_loss']:.4f}"
            )

        if (
            summary["latest_val_loss"]
            is not None
        ):
            print(
                f"Latest val_loss: "
                f"{summary['latest_val_loss']:.4f}"
            )

        if (
            summary["latest_val_perplexity"]
            is not None
        ):
            print(
                f"Latest val_perplexity: "
                f"{summary['latest_val_perplexity']:.4f}"
            )

        if (
            summary["latest_learning_rate"]
            is not None
        ):
            print(
                f"Latest learning_rate: "
                f"{summary['latest_learning_rate']:.6f}"
            )

        if self.history_path is not None:
            print(
                f"History: {self.history_path}"
            )

    def train(
        self,
        start_step: int = 0,
        best_val_loss: float | None = None,
        bad_evaluations: int = 0,
        scheduler_state_dict: (
            dict[str, Any] | None
        ) = None,
    ) -> int:
        if start_step < 0:
            raise ValueError(
                "start_step must be >= 0"
            )

        if start_step > self.config.max_steps:
            raise ValueError(
                "start_step must not exceed "
                "max_steps"
            )

        if best_val_loss is not None:
            self.early_stopping.best_val_loss = (
                best_val_loss
            )

        self.early_stopping.bad_evaluations = (
            bad_evaluations
        )

        if scheduler_state_dict is not None:
            self.scheduler.load_state_dict(
                scheduler_state_dict
            )

        if start_step >= self.config.max_steps:
            print(
                "Training already reached "
                "max_steps; nothing to do."
            )
            self._print_training_summary()
            return start_step

        completed_step = start_step

        for step in range(
            start_step + 1,
            self.config.max_steps + 1,
        ):
            completed_step = step

            self.scheduler.step(step)

            train_loss = self.train_step()

            should_evaluate = (
                step % self.config.log_interval == 0
                or step == self.config.max_steps
            )

            if should_evaluate:
                train_eval_loss, val_loss = (
                    self.evaluate()
                )

                should_stop = (
                    self._process_evaluation(
                        step=step,
                        train_loss=train_eval_loss,
                        val_loss=val_loss,
                    )
                )

                learning_rate = (
                    self.scheduler.get_last_lr()[0]
                )

                print(
                    f"Learning rate: "
                    f"{learning_rate:.6f}"
                )

                if should_stop:
                    print(
                        "Early stopping triggered."
                    )
                    break

            if (
                self.checkpoint_path is not None
                and step % self.config.checkpoint_interval
                == 0
            ):
                self.save(
                    path=self.checkpoint_path,
                    step=step,
                    train_loss=train_loss,
                    val_loss=(
                        val_loss
                        if should_evaluate
                        else train_loss
                    ),
                )

        if self.checkpoint_path is not None:
            latest = self.history.latest_record

            if latest is not None:
                self.save(
                    path=self.checkpoint_path,
                    step=latest.step,
                    train_loss=latest.train_loss,
                    val_loss=latest.val_loss,
                )

        self._print_training_summary()

        return completed_step