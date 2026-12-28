import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def perplexity_from_loss(loss: float) -> float:
    """Convert cross-entropy loss into perplexity."""

    if not math.isfinite(loss):
        raise ValueError(
            "loss must be finite"
        )

    if loss < 0:
        raise ValueError(
            "loss must be >= 0"
        )

    try:
        perplexity = math.exp(loss)
    except OverflowError as exc:
        raise ValueError(
            "loss is too large to compute perplexity"
        ) from exc

    if not math.isfinite(perplexity):
        raise ValueError(
            "perplexity must be finite"
        )

    return perplexity


@dataclass(frozen=True)
class EvaluationResult:
    """Store the result of one NOVA-LM evaluation run."""

    checkpoint: str
    checkpoint_step: int
    seed: int
    batches: int
    train_loss: float
    train_perplexity: float
    val_loss: float
    val_perplexity: float

    def __post_init__(self) -> None:
        if not self.checkpoint:
            raise ValueError(
                "checkpoint must not be empty"
            )

        if self.checkpoint_step < 0:
            raise ValueError(
                "checkpoint_step must be >= 0"
            )

        if self.seed < 0:
            raise ValueError(
                "seed must be >= 0"
            )

        if self.batches <= 0:
            raise ValueError(
                "batches must be > 0"
            )

        self._validate_loss(
            self.train_loss,
            "train_loss",
        )

        self._validate_loss(
            self.val_loss,
            "val_loss",
        )

        self._validate_perplexity(
            self.train_perplexity,
            "train_perplexity",
        )

        self._validate_perplexity(
            self.val_perplexity,
            "val_perplexity",
        )

        expected_train_perplexity = (
            perplexity_from_loss(
                self.train_loss
            )
        )

        if not math.isclose(
            self.train_perplexity,
            expected_train_perplexity,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "train_perplexity does not match "
                "train_loss"
            )

        expected_val_perplexity = (
            perplexity_from_loss(
                self.val_loss
            )
        )

        if not math.isclose(
            self.val_perplexity,
            expected_val_perplexity,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "val_perplexity does not match "
                "val_loss"
            )

    @staticmethod
    def _validate_loss(
        loss: float,
        name: str,
    ) -> None:
        if not math.isfinite(loss):
            raise ValueError(
                f"{name} must be finite"
            )

        if loss < 0:
            raise ValueError(
                f"{name} must be >= 0"
            )

    @staticmethod
    def _validate_perplexity(
        perplexity: float,
        name: str,
    ) -> None:
        if not math.isfinite(perplexity):
            raise ValueError(
                f"{name} must be finite"
            )

        if perplexity < 1.0:
            raise ValueError(
                f"{name} must be >= 1"
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert the evaluation result to a JSON-compatible dictionary."""

        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
    ) -> "EvaluationResult":
        """Create an evaluation result from persisted data."""

        required_fields = {
            "checkpoint",
            "checkpoint_step",
            "seed",
            "batches",
            "train_loss",
            "train_perplexity",
            "val_loss",
            "val_perplexity",
        }

        missing_fields = required_fields - data.keys()

        if missing_fields:
            raise ValueError(
                "evaluation result is missing fields: "
                + ", ".join(
                    sorted(missing_fields)
                )
            )

        return cls(
            checkpoint=data["checkpoint"],
            checkpoint_step=data["checkpoint_step"],
            seed=data["seed"],
            batches=data["batches"],
            train_loss=data["train_loss"],
            train_perplexity=data[
                "train_perplexity"
            ],
            val_loss=data["val_loss"],
            val_perplexity=data[
                "val_perplexity"
            ],
        )


@dataclass(frozen=True)
class RegressionCheck:
    """Describe whether an evaluation exceeds the regression tolerance."""

    current_loss: float
    baseline_loss: float | None
    tolerance: float
    allowed_loss: float | None
    regressed: bool

    def __post_init__(self) -> None:
        if not math.isfinite(self.current_loss):
            raise ValueError(
                "current_loss must be finite"
            )

        if self.current_loss < 0:
            raise ValueError(
                "current_loss must be >= 0"
            )

        if self.baseline_loss is not None:
            if not math.isfinite(
                self.baseline_loss
            ):
                raise ValueError(
                    "baseline_loss must be finite"
                )

            if self.baseline_loss < 0:
                raise ValueError(
                    "baseline_loss must be >= 0"
                )

        if not math.isfinite(
            self.tolerance
        ):
            raise ValueError(
                "tolerance must be finite"
            )

        if self.tolerance < 0:
            raise ValueError(
                "tolerance must be >= 0"
            )

        if (
            self.baseline_loss is None
            and self.allowed_loss is not None
        ):
            raise ValueError(
                "allowed_loss requires a baseline_loss"
            )

        if (
            self.baseline_loss is not None
            and self.allowed_loss is None
        ):
            raise ValueError(
                "allowed_loss is required when "
                "baseline_loss is provided"
            )

        if self.allowed_loss is not None:
            if not math.isfinite(
                self.allowed_loss
            ):
                raise ValueError(
                    "allowed_loss must be finite"
                )

            if self.allowed_loss < 0:
                raise ValueError(
                    "allowed_loss must be >= 0"
                )

    @property
    def change(self) -> float | None:
        """Return absolute validation-loss change."""

        if self.baseline_loss is None:
            return None

        return self.current_loss - self.baseline_loss

    @property
    def change_percent(self) -> float | None:
        """Return percentage change from the baseline."""

        if self.baseline_loss is None:
            return None

        if self.baseline_loss == 0:
            if self.current_loss == 0:
                return 0.0

            return math.inf

        return (
            (
                self.current_loss
                - self.baseline_loss
            )
            / self.baseline_loss
        ) * 100.0


class EvaluationHistory:
    """Persist and compare multiple NOVA-LM evaluation runs."""

    def __init__(
        self,
        results: list[EvaluationResult] | None = None,
    ) -> None:
        self.results = list(results or [])

    def add(
        self,
        result: EvaluationResult,
    ) -> None:
        """Add an evaluation result.

        A result with the same checkpoint, seed, and batch
        configuration replaces the previous result.
        """

        for index, existing in enumerate(
            self.results
        ):
            if (
                existing.checkpoint
                == result.checkpoint
                and existing.seed
                == result.seed
                and existing.batches
                == result.batches
            ):
                self.results[index] = result
                return

        self.results.append(result)

    @property
    def latest(
        self,
    ) -> EvaluationResult | None:
        """Return the most recently added evaluation."""

        if not self.results:
            return None

        return self.results[-1]

    @property
    def best_validation(
        self,
    ) -> EvaluationResult | None:
        """Return the evaluation with the lowest validation loss."""

        if not self.results:
            return None

        return min(
            self.results,
            key=lambda result: result.val_loss,
        )

    @property
    def best_perplexity(
        self,
    ) -> EvaluationResult | None:
        """Return the evaluation with the lowest validation perplexity."""

        if not self.results:
            return None

        return min(
            self.results,
            key=lambda result: result.val_perplexity,
        )

    def compare(
        self,
        limit: int | None = None,
    ) -> list[EvaluationResult]:
        """Return recent evaluation results for comparison."""

        if limit is not None and limit <= 0:
            raise ValueError(
                "limit must be > 0"
            )

        if limit is None:
            return list(self.results)

        return list(
            self.results[-limit:]
        )

    def check_regression(
        self,
        current: EvaluationResult,
        tolerance: float = 0.0,
    ) -> RegressionCheck:
        """Check whether current validation loss regressed.

        The current result must not already be present in the
        history when this method is called. The best historical
        validation loss is used as the baseline.
        """

        if not math.isfinite(
            tolerance
        ):
            raise ValueError(
                "tolerance must be finite"
            )

        if tolerance < 0:
            raise ValueError(
                "tolerance must be >= 0"
            )

        baseline = self.best_validation

        if baseline is None:
            return RegressionCheck(
                current_loss=current.val_loss,
                baseline_loss=None,
                tolerance=tolerance,
                allowed_loss=None,
                regressed=False,
            )

        allowed_loss = (
            baseline.val_loss
            * (1.0 + tolerance)
        )

        return RegressionCheck(
            current_loss=current.val_loss,
            baseline_loss=baseline.val_loss,
            tolerance=tolerance,
            allowed_loss=allowed_loss,
            regressed=(
                current.val_loss
                > allowed_loss
            ),
        )

    def summary(self) -> dict[str, Any]:
        """Return a compact comparison summary."""

        latest = self.latest
        best = self.best_validation

        return {
            "total_evaluations": len(
                self.results
            ),
            "latest_checkpoint_step": (
                None
                if latest is None
                else latest.checkpoint_step
            ),
            "latest_val_loss": (
                None
                if latest is None
                else latest.val_loss
            ),
            "latest_val_perplexity": (
                None
                if latest is None
                else latest.val_perplexity
            ),
            "best_checkpoint_step": (
                None
                if best is None
                else best.checkpoint_step
            ),
            "best_val_loss": (
                None
                if best is None
                else best.val_loss
            ),
            "best_val_perplexity": (
                None
                if best is None
                else best.val_perplexity
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [
                result.to_dict()
                for result in self.results
            ]
        }

    def save(
        self,
        path: str | Path,
    ) -> None:
        history_path = Path(path)

        history_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        history_path.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> "EvaluationHistory":
        history_path = Path(path)

        if not history_path.exists():
            return cls()

        try:
            data = json.loads(
                history_path.read_text(
                    encoding="utf-8"
                )
            )
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid evaluation history JSON: "
                f"{history_path}"
            ) from exc

        results_data = data.get("results")

        if not isinstance(
            results_data,
            list,
        ):
            raise ValueError(
                "evaluation history must contain "
                "a 'results' list"
            )

        results = [
            EvaluationResult.from_dict(item)
            for item in results_data
        ]

        return cls(results)