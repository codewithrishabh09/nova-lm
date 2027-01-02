import json
from pathlib import Path

import pytest

from nova.training.evaluation import (
    EvaluationHistory,
    EvaluationResult,
    perplexity_from_loss,
)
from nova.training.report_validation import (
    EVALUATION_REPORT_VERSION,
    validate_evaluation_report,
)


def make_result(
    checkpoint: str = "checkpoints/nova-lm.pt",
    checkpoint_step: int = 10,
    seed: int = 42,
    batches: int = 4,
    train_loss: float = 0.8,
    val_loss: float = 1.0,
) -> EvaluationResult:
    return EvaluationResult(
        checkpoint=checkpoint,
        checkpoint_step=checkpoint_step,
        seed=seed,
        batches=batches,
        train_loss=train_loss,
        train_perplexity=perplexity_from_loss(
            train_loss
        ),
        val_loss=val_loss,
        val_perplexity=perplexity_from_loss(
            val_loss
        ),
    )


def make_report(
    baseline: EvaluationResult | None = None,
    current: EvaluationResult | None = None,
    tolerance: float = 0.0,
) -> dict:
    if current is None:
        current = make_result(
            checkpoint_step=20,
            val_loss=0.9,
        )

    history = EvaluationHistory()

    if baseline is not None:
        history.add(baseline)

    regression = history.check_regression(
        current=current,
        tolerance=tolerance,
    )

    return {
        "evaluation": current.to_dict(),
        "comparison": {
            "baseline": (
                None
                if baseline is None
                else {
                    "checkpoint": baseline.checkpoint,
                    "checkpoint_step": (
                        baseline.checkpoint_step
                    ),
                    "seed": baseline.seed,
                    "batches": baseline.batches,
                    "val_loss": baseline.val_loss,
                    "val_perplexity": (
                        baseline.val_perplexity
                    ),
                }
            ),
            "change": (
                None
                if baseline is None
                else current.val_loss
                - baseline.val_loss
            ),
            "change_percent": (
                None
                if baseline is None
                else (
                    0.0
                    if baseline.val_loss == 0.0
                    and current.val_loss == 0.0
                    else None
                    if baseline.val_loss == 0.0
                    else (
                        (
                            current.val_loss
                            - baseline.val_loss
                        )
                        / baseline.val_loss
                    )
                    * 100.0
                )
            ),
            "improved": (
                None
                if baseline is None
                else current.val_loss
                < baseline.val_loss
            ),
        },
        "regression": {
            "current_loss": (
                regression.current_loss
            ),
            "baseline_loss": (
                regression.baseline_loss
            ),
            "tolerance": regression.tolerance,
            "allowed_loss": (
                regression.allowed_loss
            ),
            "change": regression.change,
            "change_percent": (
                regression.change_percent
            ),
            "regressed": regression.regressed,
        },
        "metadata": {
            "report_version": (
                EVALUATION_REPORT_VERSION
            ),
            "total_evaluations": (
                1
                if baseline is None
                else 2
            ),
            "generated_at_utc": (
                "2026-12-25T12:00:00+00:00"
            ),
        },
    }


def test_valid_report_passes_validation():
    report = make_report(
        baseline=make_result(
            checkpoint_step=10,
            val_loss=1.0,
        ),
        current=make_result(
            checkpoint_step=20,
            val_loss=0.9,
        ),
    )

    result = validate_evaluation_report(
        report
    )

    assert result.valid is True
    assert result.errors == ()
    assert (
        result.report_version
        == EVALUATION_REPORT_VERSION
    )


def test_report_without_baseline_passes():
    report = make_report()

    result = validate_evaluation_report(
        report
    )

    assert result.valid is True
    assert result.errors == ()


def test_missing_section_fails():
    report = make_report()
    del report["regression"]

    result = validate_evaluation_report(
        report
    )

    assert result.valid is False
    assert any(
        "regression must be an object"
        in error
        for error in result.section_errors[
            "regression"
        ]
    )


def test_invalid_evaluation_fails():
    report = make_report()

    report["evaluation"][
        "val_loss"
    ] = -1.0

    result = validate_evaluation_report(
        report
    )

    assert result.valid is False
    assert result.section_errors[
        "evaluation"
    ]


def test_invalid_report_version_fails():
    report = make_report()

    report["metadata"][
        "report_version"
    ] = 999

    result = validate_evaluation_report(
        report
    )

    assert result.valid is False
    assert any(
        "report_version must be 1"
        in error
        for error in result.section_errors[
            "metadata"
        ]
    )


def test_invalid_timestamp_fails():
    report = make_report()

    report["metadata"][
        "generated_at_utc"
    ] = "not-a-timestamp"

    result = validate_evaluation_report(
        report
    )

    assert result.valid is False
    assert result.section_errors[
        "metadata"
    ]


def test_comparison_change_mismatch_fails():
    report = make_report(
        baseline=make_result(
            checkpoint_step=10,
            val_loss=1.0,
        ),
        current=make_result(
            checkpoint_step=20,
            val_loss=0.9,
        ),
    )

    report["comparison"]["change"] = 123.0

    result = validate_evaluation_report(
        report
    )

    assert result.valid is False
    assert result.section_errors[
        "comparison"
    ]


def test_regression_threshold_mismatch_fails():
    report = make_report(
        baseline=make_result(
            checkpoint_step=10,
            val_loss=1.0,
        ),
        current=make_result(
            checkpoint_step=20,
            val_loss=1.2,
        ),
        tolerance=0.05,
    )

    report["regression"][
        "allowed_loss"
    ] = 999.0

    result = validate_evaluation_report(
        report
    )

    assert result.valid is False
    assert result.section_errors[
        "regression"
    ]


def test_zero_baseline_allows_null_change_percent():
    report = make_report(
        baseline=make_result(
            checkpoint_step=10,
            val_loss=0.0,
        ),
        current=make_result(
            checkpoint_step=20,
            val_loss=1.0,
        ),
    )

    report["comparison"][
        "change_percent"
    ] = None

    report["regression"][
        "change_percent"
    ] = None

    result = validate_evaluation_report(
        report
    )

    assert result.valid is True
    assert result.errors == ()


def test_non_object_report_fails():
    result = validate_evaluation_report(
        []
    )

    assert result.valid is False
    assert result.errors


def test_validator_accepts_persisted_json(tmp_path: Path):
    report = make_report(
        baseline=make_result(
            checkpoint_step=10,
            val_loss=1.0,
        ),
        current=make_result(
            checkpoint_step=20,
            val_loss=0.9,
        ),
    )

    report_path = (
        tmp_path / "latest.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    loaded = json.loads(
        report_path.read_text(
            encoding="utf-8"
        )
    )

    result = validate_evaluation_report(
        loaded
    )

    assert result.valid is True
    assert result.errors == ()


@pytest.mark.parametrize(
    "field",
    [
        "checkpoint",
        "checkpoint_step",
        "seed",
        "batches",
        "train_loss",
        "train_perplexity",
        "val_loss",
        "val_perplexity",
    ],
)
def test_required_evaluation_fields_are_validated(
    field: str,
):
    report = make_report()

    del report["evaluation"][field]

    result = validate_evaluation_report(
        report
    )

    assert result.valid is False
    assert result.section_errors[
        "evaluation"
    ]