from dataclasses import dataclass
import math


@dataclass
class EarlyStopping:
    """Track validation loss and decide when training should stop."""

    patience: int = 0
    best_val_loss: float | None = None
    bad_evaluations: int = 0

    def __post_init__(self) -> None:
        if self.patience < 0:
            raise ValueError("patience must be >= 0")

        if self.bad_evaluations < 0:
            raise ValueError("bad_evaluations must be >= 0")

        if self.best_val_loss is not None:
            self._validate_loss(self.best_val_loss)

    @staticmethod
    def _validate_loss(val_loss: float) -> None:
        if not math.isfinite(val_loss):
            raise ValueError("validation loss must be finite")

        if val_loss < 0:
            raise ValueError("validation loss must be >= 0")

    def update(self, val_loss: float) -> bool:
        """Update state and return True when validation loss improves."""

        self._validate_loss(val_loss)

        if self.best_val_loss is None or val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.bad_evaluations = 0
            return True

        self.bad_evaluations += 1
        return False

    @property
    def should_stop(self) -> bool:
        """Return whether patience has been exhausted."""

        if self.patience == 0:
            return False

        return self.bad_evaluations >= self.patience