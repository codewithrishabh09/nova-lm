from dataclasses import dataclass

import torch

from nova.data.language_dataset import LanguageModelDataset
from nova.model.nova_lm import NOVALM
from nova.training.checkpoint import save_checkpoint
from nova.training.evaluate import estimate_loss
from nova.tokenizer.character import CharacterTokenizer


@dataclass(frozen=True)
class TrainingConfig:
    max_steps: int = 300
    batch_size: int = 2
    learning_rate: float = 3e-3
    log_interval: int = 25
    gradient_clip: float = 1.0

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError(
                "max_steps must be positive"
            )

        if self.batch_size <= 0:
            raise ValueError(
                "batch_size must be positive"
            )

        if self.learning_rate <= 0:
            raise ValueError(
                "learning_rate must be positive"
            )

        if self.log_interval <= 0:
            raise ValueError(
                "log_interval must be positive"
            )

        if self.gradient_clip <= 0:
            raise ValueError(
                "gradient_clip must be positive"
            )


class Trainer:
    def __init__(
        self,
        model: NOVALM,
        optimizer: torch.optim.Optimizer,
        train_dataset: LanguageModelDataset,
        val_dataset: LanguageModelDataset,
        tokenizer: CharacterTokenizer,
        config: TrainingConfig,
        checkpoint_path: str,
    ) -> None:
        self.model = model
        self.optimizer = optimizer

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self.tokenizer = tokenizer
        self.config = config

        self.checkpoint_path = checkpoint_path

        self.current_step = 0
        self.last_train_loss = 0.0
        self.last_val_loss = 0.0

    @staticmethod
    def get_batch(
        dataset: LanguageModelDataset,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices = torch.randint(
            0,
            len(dataset),
            (batch_size,),
        )

        inputs = []
        targets = []

        for index in indices:
            x, y = dataset[index]
            inputs.append(x)
            targets.append(y)

        return (
            torch.stack(inputs),
            torch.stack(targets),
        )

    def train_step(self) -> float:
        self.model.train()

        inputs, targets = self.get_batch(
            self.train_dataset,
            self.config.batch_size,
        )

        self.optimizer.zero_grad()

        _, loss = self.model(
            inputs,
            targets,
        )

        if loss is None:
            raise RuntimeError(
                "Training loss was not computed"
            )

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

    def save(self) -> None:
        save_checkpoint(
            path=self.checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            step=self.current_step,
            train_loss=self.last_train_loss,
            val_loss=self.last_val_loss,
            tokenizer=self.tokenizer,
        )

    def train(self) -> None:
        print("Starting NOVA-LM training")
        print(
            f"Parameters: "
            f"{sum(p.numel() for p in self.model.parameters()):,}"
        )
        print(
            f"Steps: {self.config.max_steps}"
        )
        print()

        for step in range(
            self.config.max_steps
        ):
            self.current_step = step + 1

            self.train_step()

            if (
                step % self.config.log_interval == 0
                or step == self.config.max_steps - 1
            ):
                (
                    self.last_train_loss,
                    self.last_val_loss,
                ) = self.evaluate()

                print(
                    f"step={self.current_step:04d} "
                    f"train_loss="
                    f"{self.last_train_loss:.4f} "
                    f"val_loss="
                    f"{self.last_val_loss:.4f}"
                )

        self.save()

        print()
        print("Training complete.")
        print(
            f"Checkpoint saved to: "
            f"{self.checkpoint_path}"
        )