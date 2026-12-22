from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

from nova.training.evaluation import (
    perplexity_from_loss,
)


@dataclass(frozen=True)
class TrainingRecord:
    """A single recorded training evaluation."""

    step: int
    train_loss: float
    val_loss: float
    learning_rate: float
    val_perplexity: float

    def __post_init__(self) -> None:
        if self.step <= 0:
            raise ValueError(
                "step must be positive"
            )

        if not math.isfinite(self.train_loss):
            raise ValueError(
                "train_loss must be finite"
            )

        if self.train_loss < 0:
            raise ValueError(
                "train_loss must be >= 0"
            )

        if not math.isfinite(self.val_loss):
            raise ValueError(
                "val_loss must be finite"
            )

        if self.val_loss < 0:
            raise ValueError(
                "val_loss must be >= 0"
            )

        if not math.isfinite(self.learning_rate):
            raise ValueError(
                "learning_rate must be finite"
            )

        if self.learning_rate < 0:
            raise ValueError(
                "learning_rate must be >= 0"
            )

        if not math.isfinite(self.val_perplexity):
            raise ValueError(
                "val_perplexity must be finite"
            )

        if self.val_perplexity < 1.0:
            raise ValueError(
                "val_perplexity must be >= 1"
            )

        expected_perplexity = perplexity_from_loss(
            self.val_loss
        )

        if not math.isclose(
            self.val_perplexity,
            expected_perplexity,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "val_perplexity does not match "
                "val_loss"
            )


class TrainingHistory:
    """Store and persist lightweight NOVA-LM training metrics."""

    def __init__(
        self,
        records: list[TrainingRecord] | None = None,
    ) -> None:
        self.records = list(records or [])
        self._validate_records()
        self.records.sort(
            key=lambda record: record.step
        )

    def _validate_records(self) -> None:
        seen_steps: set[int] = set()

        for record in self.records:
            if record.step in seen_steps:
                raise ValueError(
                    f"duplicate training step: "
                    f"{record.step}"
                )

            seen_steps.add(record.step)

    def add(
        self,
        step: int,
        train_loss: float,
        val_loss: float,
        learning_rate: float,
    ) -> None:
        record = TrainingRecord(
            step=step,
            train_loss=train_loss,
            val_loss=val_loss,
            learning_rate=learning_rate,
            val_perplexity=perplexity_from_loss(
                val_loss
            ),
        )

        for index, existing in enumerate(
            self.records
        ):
            if existing.step == step:
                self.records[index] = record
                self.records.sort(
                    key=lambda item: item.step
                )
                return

        self.records.append(record)
        self.records.sort(
            key=lambda item: item.step
        )

    @property
    def best_record(
        self,
    ) -> TrainingRecord | None:
        if not self.records:
            return None

        return min(
            self.records,
            key=lambda record: record.val_loss,
        )

    @property
    def best_val_loss(
        self,
    ) -> float | None:
        record = self.best_record

        if record is None:
            return None

        return record.val_loss

    @property
    def best_step(self) -> int | None:
        record = self.best_record

        if record is None:
            return None

        return record.step

    @property
    def best_val_perplexity(
        self,
    ) -> float | None:
        record = self.best_record

        if record is None:
            return None

        return record.val_perplexity

    @property
    def latest_record(
        self,
    ) -> TrainingRecord | None:
        if not self.records:
            return None

        return self.records[-1]

    def summary(self) -> dict[str, Any]:
        latest = self.latest_record
        best = self.best_record

        return {
            "total_evaluations": len(
                self.records
            ),
            "best_val_loss": (
                None
                if best is None
                else best.val_loss
            ),
            "best_step": (
                None
                if best is None
                else best.step
            ),
            "best_val_perplexity": (
                None
                if best is None
                else best.val_perplexity
            ),
            "latest_step": (
                None
                if latest is None
                else latest.step
            ),
            "latest_train_loss": (
                None
                if latest is None
                else latest.train_loss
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
            "latest_learning_rate": (
                None
                if latest is None
                else latest.learning_rate
            ),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "records": [
                asdict(record)
                for record in self.records
            ]
        }

    def save(self, path: str | Path) -> None:
        history_path = Path(path)
        history_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        history_path.write_text(
            json.dumps(
                self.state_dict(),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> "TrainingHistory":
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
                f"Invalid training history JSON: "
                f"{history_path}"
            ) from exc

        records_data = (
            data.get("records")
            if isinstance(data, dict)
            else None
        )

        if not isinstance(records_data, list):
            raise ValueError(
                "training history must contain a records list"
            )

        records = []

        for item in records_data:
            val_loss = item["val_loss"]

            val_perplexity = item.get(
                "val_perplexity",
                perplexity_from_loss(val_loss),
            )

            records.append(
                TrainingRecord(
                    step=item["step"],
                    train_loss=item["train_loss"],
                    val_loss=val_loss,
                    learning_rate=item[
                        "learning_rate"
                    ],
                    val_perplexity=val_perplexity,
                )
            )

        return cls(records)

    def clear(self) -> None:
        self.records.clear()