import json
import math

import pytest

from nova.training.evaluation import (
    perplexity_from_loss,
)
from nova.training.metrics import (
    TrainingHistory,
    TrainingRecord,
)


def test_training_record_accepts_valid_values() -> None:
    record = TrainingRecord(
        step=10,
        train_loss=1.5,
        val_loss=2.0,
        learning_rate=0.001,
        val_perplexity=math.exp(2.0),
    )

    assert record.step == 10
    assert record.train_loss == 1.5
    assert record.val_loss == 2.0
    assert record.learning_rate == 0.001
    assert record.val_perplexity == pytest.approx(
        math.exp(2.0)
    )


def test_training_record_rejects_non_positive_step() -> None:
    with pytest.raises(
        ValueError,
        match="step must be positive",
    ):
        TrainingRecord(
            step=0,
            train_loss=1.0,
            val_loss=1.0,
            learning_rate=0.001,
            val_perplexity=math.e,
        )


def test_training_record_rejects_negative_train_loss() -> None:
    with pytest.raises(
        ValueError,
        match="train_loss must be >= 0",
    ):
        TrainingRecord(
            step=1,
            train_loss=-1.0,
            val_loss=1.0,
            learning_rate=0.001,
            val_perplexity=math.e,
        )


def test_training_record_rejects_invalid_train_loss() -> None:
    with pytest.raises(
        ValueError,
        match="train_loss must be finite",
    ):
        TrainingRecord(
            step=1,
            train_loss=float("nan"),
            val_loss=1.0,
            learning_rate=0.001,
            val_perplexity=math.e,
        )


def test_training_record_rejects_negative_val_loss() -> None:
    with pytest.raises(
        ValueError,
        match="val_loss must be >= 0",
    ):
        TrainingRecord(
            step=1,
            train_loss=1.0,
            val_loss=-1.0,
            learning_rate=0.001,
            val_perplexity=1.0,
        )


def test_training_record_rejects_invalid_val_loss() -> None:
    with pytest.raises(
        ValueError,
        match="val_loss must be finite",
    ):
        TrainingRecord(
            step=1,
            train_loss=1.0,
            val_loss=float("nan"),
            learning_rate=0.001,
            val_perplexity=1.0,
        )


def test_training_record_rejects_negative_learning_rate() -> None:
    with pytest.raises(
        ValueError,
        match="learning_rate must be >= 0",
    ):
        TrainingRecord(
            step=1,
            train_loss=1.0,
            val_loss=1.0,
            learning_rate=-0.001,
            val_perplexity=math.e,
        )


def test_training_record_rejects_invalid_learning_rate() -> None:
    with pytest.raises(
        ValueError,
        match="learning_rate must be finite",
    ):
        TrainingRecord(
            step=1,
            train_loss=1.0,
            val_loss=1.0,
            learning_rate=float("nan"),
            val_perplexity=math.e,
        )


def test_training_record_rejects_invalid_perplexity() -> None:
    with pytest.raises(
        ValueError,
        match="val_perplexity must be finite",
    ):
        TrainingRecord(
            step=1,
            train_loss=1.0,
            val_loss=1.0,
            learning_rate=0.001,
            val_perplexity=float("nan"),
        )


def test_training_record_rejects_perplexity_below_one() -> None:
    with pytest.raises(
        ValueError,
        match="val_perplexity must be >= 1",
    ):
        TrainingRecord(
            step=1,
            train_loss=1.0,
            val_loss=1.0,
            learning_rate=0.001,
            val_perplexity=0.5,
        )


def test_training_record_rejects_mismatched_perplexity() -> None:
    with pytest.raises(
        ValueError,
        match="does not match val_loss",
    ):
        TrainingRecord(
            step=1,
            train_loss=1.0,
            val_loss=2.0,
            learning_rate=0.001,
            val_perplexity=5.0,
        )


def test_history_sorts_records_by_step() -> None:
    history = TrainingHistory()

    history.add(
        step=20,
        train_loss=1.0,
        val_loss=2.0,
        learning_rate=0.001,
    )

    history.add(
        step=10,
        train_loss=1.2,
        val_loss=2.2,
        learning_rate=0.002,
    )

    assert [
        record.step
        for record in history.records
    ] == [10, 20]


def test_history_replaces_duplicate_step() -> None:
    history = TrainingHistory()

    history.add(
        step=10,
        train_loss=1.5,
        val_loss=2.0,
        learning_rate=0.001,
    )

    history.add(
        step=10,
        train_loss=1.2,
        val_loss=1.8,
        learning_rate=0.0008,
    )

    assert len(history.records) == 1
    assert history.records[0].train_loss == 1.2
    assert history.records[0].val_loss == 1.8
    assert history.records[0].val_perplexity == pytest.approx(
        perplexity_from_loss(1.8)
    )


def test_history_calculates_perplexity() -> None:
    history = TrainingHistory()

    history.add(
        step=10,
        train_loss=1.0,
        val_loss=2.0,
        learning_rate=0.001,
    )

    assert history.records[0].val_perplexity == pytest.approx(
        math.exp(2.0)
    )


def test_history_best_record() -> None:
    history = TrainingHistory()

    history.add(10, 1.5, 2.5, 0.002)
    history.add(20, 1.2, 1.8, 0.001)
    history.add(30, 1.1, 2.0, 0.0008)

    assert history.best_record is not None
    assert history.best_record.step == 20
    assert history.best_val_loss == 1.8
    assert history.best_step == 20
    assert history.best_val_perplexity == pytest.approx(
        math.exp(1.8)
    )


def test_history_latest_record() -> None:
    history = TrainingHistory()

    history.add(10, 1.5, 2.5, 0.002)
    history.add(20, 1.2, 1.8, 0.001)

    assert history.latest_record is not None
    assert history.latest_record.step == 20


def test_history_summary_contains_perplexity() -> None:
    history = TrainingHistory()

    history.add(
        10,
        1.5,
        2.0,
        0.001,
    )

    summary = history.summary()

    assert summary[
        "best_val_perplexity"
    ] == pytest.approx(math.exp(2.0))

    assert summary[
        "latest_val_perplexity"
    ] == pytest.approx(math.exp(2.0))


def test_history_state_dict_contains_perplexity() -> None:
    history = TrainingHistory()

    history.add(
        10,
        1.5,
        2.0,
        0.001,
    )

    state = history.state_dict()

    assert (
        state["records"][0][
            "val_perplexity"
        ]
        == pytest.approx(math.exp(2.0))
    )


def test_history_save_and_load(
    tmp_path,
) -> None:
    path = tmp_path / "history.json"

    history = TrainingHistory()

    history.add(
        10,
        1.5,
        2.0,
        0.001,
    )

    history.save(path)

    loaded = TrainingHistory.load(path)

    assert len(loaded.records) == 1
    assert loaded.records[0] == history.records[0]


def test_history_loads_legacy_record(
    tmp_path,
) -> None:
    path = tmp_path / "legacy-history.json"

    path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "step": 10,
                        "train_loss": 1.5,
                        "val_loss": 2.0,
                        "learning_rate": 0.001,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    history = TrainingHistory.load(path)

    assert len(history.records) == 1
    assert history.records[0].val_perplexity == pytest.approx(
        math.exp(2.0)
    )


def test_history_missing_file_is_empty(
    tmp_path,
) -> None:
    history = TrainingHistory.load(
        tmp_path / "missing.json"
    )

    assert history.records == []


def test_history_invalid_json_raises(
    tmp_path,
) -> None:
    path = tmp_path / "invalid.json"

    path.write_text(
        "{invalid",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Invalid training history JSON",
    ):
        TrainingHistory.load(path)


def test_history_invalid_records_container_raises(
    tmp_path,
) -> None:
    path = tmp_path / "invalid.json"

    path.write_text(
        json.dumps(
            {
                "records": {}
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="records list",
    ):
        TrainingHistory.load(path)


def test_history_clear() -> None:
    history = TrainingHistory()

    history.add(
        10,
        1.5,
        2.0,
        0.001,
    )

    history.clear()

    assert history.records == []