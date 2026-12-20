import math

import pytest

from nova.training.early_stopping import EarlyStopping
from nova.training.trainer import TrainingConfig


def test_early_stopping_first_value_is_best() -> None:
    stopping = EarlyStopping(patience=3)

    improved = stopping.update(1.5)

    assert improved is True
    assert stopping.best_val_loss == 1.5
    assert stopping.bad_evaluations == 0
    assert stopping.should_stop is False


def test_worse_validation_loss_increments_bad_evaluations() -> None:
    stopping = EarlyStopping(
        patience=3,
        best_val_loss=1.0,
    )

    improved = stopping.update(1.2)

    assert improved is False
    assert stopping.best_val_loss == 1.0
    assert stopping.bad_evaluations == 1
    assert stopping.should_stop is False


def test_equal_validation_loss_counts_as_bad_evaluation() -> None:
    stopping = EarlyStopping(
        patience=2,
        best_val_loss=1.0,
    )

    improved = stopping.update(1.0)

    assert improved is False
    assert stopping.bad_evaluations == 1


def test_improvement_resets_bad_evaluations() -> None:
    stopping = EarlyStopping(
        patience=3,
        best_val_loss=1.0,
        bad_evaluations=2,
    )

    improved = stopping.update(0.8)

    assert improved is True
    assert stopping.best_val_loss == 0.8
    assert stopping.bad_evaluations == 0
    assert stopping.should_stop is False


def test_patience_triggers_stop() -> None:
    stopping = EarlyStopping(
        patience=2,
        best_val_loss=1.0,
    )

    stopping.update(1.1)
    assert stopping.should_stop is False

    stopping.update(1.2)

    assert stopping.bad_evaluations == 2
    assert stopping.should_stop is True


def test_zero_patience_disables_stopping() -> None:
    stopping = EarlyStopping(
        patience=0,
        best_val_loss=1.0,
    )

    stopping.update(1.1)
    stopping.update(1.2)
    stopping.update(1.3)

    assert stopping.bad_evaluations == 3
    assert stopping.should_stop is False


@pytest.mark.parametrize(
    "invalid_loss",
    [
        -1.0,
        math.inf,
        -math.inf,
        math.nan,
    ],
)
def test_invalid_validation_loss_is_rejected(
    invalid_loss: float,
) -> None:
    stopping = EarlyStopping(patience=3)

    with pytest.raises(ValueError):
        stopping.update(invalid_loss)


def test_invalid_patience_is_rejected() -> None:
    with pytest.raises(ValueError):
        EarlyStopping(patience=-1)


def test_training_config_accepts_early_stopping() -> None:
    config = TrainingConfig(
        early_stopping_patience=3,
    )

    assert config.early_stopping_patience == 3


def test_training_config_rejects_negative_patience() -> None:
    with pytest.raises(ValueError):
        TrainingConfig(
            early_stopping_patience=-1,
        )