import math
from typing import Any

import torch


class LearningRateScheduler:
    """Warmup followed by cosine learning-rate decay."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_steps: int,
        warmup_steps: int = 0,
        min_learning_rate: float = 0.0,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be > 0")

        if warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")

        if warmup_steps > max_steps:
            raise ValueError(
                "warmup_steps must be <= max_steps"
            )

        if min_learning_rate < 0:
            raise ValueError(
                "min_learning_rate must be >= 0"
            )

        self.optimizer = optimizer
        self.max_steps = max_steps
        self.warmup_steps = warmup_steps
        self.min_learning_rate = min_learning_rate

        self.base_lrs = [
            group["lr"]
            for group in optimizer.param_groups
        ]

        if any(
            min_learning_rate > base_lr
            for base_lr in self.base_lrs
        ):
            raise ValueError(
                "min_learning_rate must not exceed "
                "the optimizer learning rate"
            )

        self.last_step = 0

        self._set_learning_rate(
            self._learning_rate_for_step(0)
        )

    def _learning_rate_for_step(
        self,
        step: int,
    ) -> float:
        if step < 0:
            raise ValueError("step must be >= 0")

        if step <= self.warmup_steps and self.warmup_steps > 0:
            return self.base_lrs[0] * (
                step / self.warmup_steps
            )

        if step >= self.max_steps:
            return self.min_learning_rate

        decay_steps = self.max_steps - self.warmup_steps
        decay_position = step - self.warmup_steps

        cosine_decay = 0.5 * (
            1.0
            + math.cos(
                math.pi
                * decay_position
                / decay_steps
            )
        )

        return (
            self.min_learning_rate
            + (
                self.base_lrs[0]
                - self.min_learning_rate
            )
            * cosine_decay
        )

    def _set_learning_rate(
        self,
        learning_rate: float,
    ) -> None:
        for group, base_lr in zip(
            self.optimizer.param_groups,
            self.base_lrs,
        ):
            if base_lr == self.base_lrs[0]:
                group["lr"] = learning_rate
            else:
                scale = (
                    learning_rate
                    / self.base_lrs[0]
                )
                group["lr"] = base_lr * scale

    def step(self, step: int) -> float:
        """Update the optimizer learning rate."""

        learning_rate = self._learning_rate_for_step(step)

        self._set_learning_rate(learning_rate)

        self.last_step = step

        return learning_rate

    def get_last_lr(self) -> list[float]:
        """Return the current learning rates."""

        return [
            group["lr"]
            for group in self.optimizer.param_groups
        ]

    def state_dict(self) -> dict[str, Any]:
        """Return scheduler state for checkpointing."""

        return {
            "max_steps": self.max_steps,
            "warmup_steps": self.warmup_steps,
            "min_learning_rate": self.min_learning_rate,
            "base_lrs": self.base_lrs,
            "last_step": self.last_step,
        }

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
    ) -> None:
        """Restore scheduler state."""

        if state_dict["max_steps"] != self.max_steps:
            raise ValueError(
                "Checkpoint max_steps does not match "
                "current scheduler configuration"
            )

        if state_dict["warmup_steps"] != self.warmup_steps:
            raise ValueError(
                "Checkpoint warmup_steps does not match "
                "current scheduler configuration"
            )

        self.base_lrs = list(
            state_dict["base_lrs"]
        )
        self.last_step = state_dict["last_step"]

        self._set_learning_rate(
            self._learning_rate_for_step(
                self.last_step
            )
        )