import math

import pytest

from nova.training.evaluation import (
    EvaluationHistory,
    EvaluationResult,
    perplexity_from_loss,
)


def make_result(
    step: int,
    val_loss: float,
) -> EvaluationResult:
    train_loss = val_loss + 0.2

    return EvaluationResult(
        checkpoint=f"checkpoint-{step}.pt",
        checkpoint_step=step,
        seed=42,
        batches=4,
        train_loss=train_loss,
        train_perplexity=perplexity_from_loss(
            train_loss
        ),
        val_loss=val_loss,
        val_perplexity=perplexity_from_loss(
            val_loss
        ),
    )


def test_no_baseline_is_not_a_regression() -> None:
    history = EvaluationHistory()
    current = make_result(100, 2.0)

    result = history.check_regression(
        current
    )

    assert result.baseline_loss is None
    assert result.allowed_loss is None
    assert result.regressed is False
    assert result.change is None
    assert result.change_percent is None


def test_improved_loss_is_not_a_regression() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.0),
        ]
    )

    current = make_result(200, 1.8)

    result = history.check_regression(
        current
    )

    assert result.baseline_loss == 2.0
    assert result.allowed_loss == 2.0
    assert result.regressed is False
    assert result.change == pytest.approx(-0.2)
    assert result.change_percent == pytest.approx(-10.0)


def test_equal_loss_is_not_a_regression() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.0),
        ]
    )

    current = make_result(200, 2.0)

    result = history.check_regression(
        current
    )

    assert result.regressed is False
    assert result.change == pytest.approx(0.0)
    assert result.change_percent == pytest.approx(0.0)


def test_regression_without_tolerance_is_detected() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.0),
        ]
    )

    current = make_result(200, 2.1)

    result = history.check_regression(
        current
    )

    assert result.baseline_loss == 2.0
    assert result.allowed_loss == 2.0
    assert result.regressed is True
    assert result.change == pytest.approx(0.1)
    assert result.change_percent == pytest.approx(5.0)


def test_regression_within_tolerance_is_allowed() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.0),
        ]
    )

    current = make_result(200, 2.08)

    result = history.check_regression(
        current,
        tolerance=0.05,
    )

    assert result.allowed_loss == pytest.approx(
        2.1
    )
    assert result.regressed is False


def test_regression_above_tolerance_is_detected() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.0),
        ]
    )

    current = make_result(200, 2.11)

    result = history.check_regression(
        current,
        tolerance=0.05,
    )

    assert result.allowed_loss == pytest.approx(
        2.1
    )
    assert result.regressed is True


def test_best_historical_result_is_used_as_baseline() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.5),
            make_result(200, 1.8),
            make_result(300, 2.0),
        ]
    )

    current = make_result(400, 1.9)

    result = history.check_regression(
        current
    )

    assert result.baseline_loss == pytest.approx(
        1.8
    )
    assert result.regressed is True


def test_zero_baseline_handles_nonzero_current_loss() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 0.0),
        ]
    )

    current = make_result(200, 0.1)

    result = history.check_regression(
        current
    )

    assert result.baseline_loss == 0.0
    assert result.allowed_loss == 0.0
    assert result.regressed is True
    assert math.isinf(
        result.change_percent
    )


def test_zero_baseline_and_zero_current_is_not_regression() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 0.0),
        ]
    )

    current = make_result(200, 0.0)

    result = history.check_regression(
        current
    )

    assert result.regressed is False
    assert result.change_percent == 0.0


@pytest.mark.parametrize(
    "tolerance",
    [
        -0.01,
        -1.0,
    ],
)
def test_negative_tolerance_is_rejected(
    tolerance: float,
) -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.0),
        ]
    )

    with pytest.raises(
        ValueError,
        match="tolerance must be >= 0",
    ):
        history.check_regression(
            make_result(200, 2.1),
            tolerance=tolerance,
        )


def test_non_finite_tolerance_is_rejected() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.0),
        ]
    )

    with pytest.raises(
        ValueError,
        match="tolerance must be finite",
    ):
        history.check_regression(
            make_result(200, 2.1),
            tolerance=float("inf"),
        )