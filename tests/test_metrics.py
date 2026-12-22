from pathlib import Path

import pytest

from nova.training.metrics import (
    TrainingHistory,
    TrainingRecord,
)


def test_training_record_accepts_valid_values() -> None:
    record = TrainingRecord(
        step=10,
        train_loss=1.25,
        val_loss=1.50,
        learning_rate=0.001,
    )

    assert record.step == 10
    assert record.train_loss == 1.25
    assert record.val_loss == 1.50
    assert record.learning_rate == 0.001


@pytest.mark.parametrize(
    "step",
    [0, -1],
)
def test_training_record_rejects_invalid_step(
    step: int,
) -> None:
    with pytest.raises(ValueError):
        TrainingRecord(
            step=step,
            train_loss=1.0,
            val_loss=1.0,
            learning_rate=0.001,
        )


@pytest.mark.parametrize(
    "train_loss",
    [-1.0, float("nan"), float("inf")],
)
def test_training_record_rejects_invalid_train_loss(
    train_loss: float,
) -> None:
    with pytest.raises(ValueError):
        TrainingRecord(
            step=1,
            train_loss=train_loss,
            val_loss=1.0,
            learning_rate=0.001,
        )


@pytest.mark.parametrize(
    "val_loss",
    [-1.0, float("nan"), float("inf")],
)
def test_training_record_rejects_invalid_val_loss(
    val_loss: float,
) -> None:
    with pytest.raises(ValueError):
        TrainingRecord(
            step=1,
            train_loss=1.0,
            val_loss=val_loss,
            learning_rate=0.001,
        )


@pytest.mark.parametrize(
    "learning_rate",
    [-1.0, float("nan"), float("inf")],
)
def test_training_record_rejects_invalid_learning_rate(
    learning_rate: float,
) -> None:
    with pytest.raises(ValueError):
        TrainingRecord(
            step=1,
            train_loss=1.0,
            val_loss=1.0,
            learning_rate=learning_rate,
        )


def test_history_adds_records() -> None:
    history = TrainingHistory()

    history.add(
        step=25,
        train_loss=2.0,
        val_loss=2.2,
        learning_rate=0.002,
    )

    assert len(history.records) == 1
    assert history.records[0].step == 25


def test_history_keeps_records_sorted() -> None:
    history = TrainingHistory()

    history.add(50, 1.5, 1.7, 0.001)
    history.add(25, 2.0, 2.2, 0.002)
    history.add(75, 1.2, 1.4, 0.0008)

    assert [
        record.step
        for record in history.records
    ] == [25, 50, 75]


def test_duplicate_step_is_replaced() -> None:
    history = TrainingHistory()

    history.add(
        step=25,
        train_loss=2.0,
        val_loss=2.2,
        learning_rate=0.002,
    )

    history.add(
        step=25,
        train_loss=1.8,
        val_loss=2.0,
        learning_rate=0.0018,
    )

    assert len(history.records) == 1

    record = history.records[0]

    assert record.train_loss == 1.8
    assert record.val_loss == 2.0
    assert record.learning_rate == 0.0018


def test_best_record() -> None:
    history = TrainingHistory()

    history.add(25, 2.0, 2.2, 0.002)
    history.add(50, 1.7, 1.8, 0.0015)
    history.add(75, 1.5, 1.6, 0.001)

    assert history.best_record is not None
    assert history.best_record.step == 75
    assert history.best_val_loss == 1.6
    assert history.best_step == 75


def test_latest_record() -> None:
    history = TrainingHistory()

    history.add(25, 2.0, 2.2, 0.002)
    history.add(50, 1.7, 1.8, 0.0015)

    assert history.latest_record is not None
    assert history.latest_record.step == 50


def test_empty_history_properties() -> None:
    history = TrainingHistory()

    assert history.best_record is None
    assert history.best_val_loss is None
    assert history.best_step is None
    assert history.latest_record is None


def test_history_save_and_load(
    tmp_path: Path,
) -> None:
    history_path = (
        tmp_path / "training-history.json"
    )

    history = TrainingHistory()

    history.add(25, 2.0, 2.2, 0.002)
    history.add(50, 1.7, 1.8, 0.0015)

    history.save(history_path)

    assert history_path.exists()

    loaded = TrainingHistory.load(
        history_path
    )

    assert loaded.records == history.records


def test_missing_history_loads_empty(
    tmp_path: Path,
) -> None:
    history_path = (
        tmp_path / "missing-history.json"
    )

    history = TrainingHistory.load(
        history_path
    )

    assert history.records == []


def test_invalid_history_json_fails(
    tmp_path: Path,
) -> None:
    history_path = (
        tmp_path / "history.json"
    )

    history_path.write_text(
        "{invalid",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        TrainingHistory.load(
            history_path
        )


def test_history_requires_records_list(
    tmp_path: Path,
) -> None:
    history_path = (
        tmp_path / "history.json"
    )

    history_path.write_text(
        '{"records": {}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        TrainingHistory.load(
            history_path
        )


def test_summary() -> None:
    history = TrainingHistory()

    history.add(25, 2.0, 2.2, 0.002)
    history.add(50, 1.7, 1.8, 0.0015)

    summary = history.summary()

    assert summary == {
        "total_evaluations": 2,
        "best_val_loss": 1.8,
        "best_step": 50,
        "latest_step": 50,
        "latest_train_loss": 1.7,
        "latest_val_loss": 1.8,
        "latest_learning_rate": 0.0015,
    }


def test_state_dict() -> None:
    history = TrainingHistory()

    history.add(25, 2.0, 2.2, 0.002)

    state = history.state_dict()

    assert state["records"] == [
        {
            "step": 25,
            "train_loss": 2.0,
            "val_loss": 2.2,
            "learning_rate": 0.002,
        }
    ]


def test_clear() -> None:
    history = TrainingHistory()

    history.add(25, 2.0, 2.2, 0.002)

    history.clear()

    assert history.records == []