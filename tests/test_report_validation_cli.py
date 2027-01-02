import json
import sys
from pathlib import Path

import pytest

from nova.training.evaluation import (
    EvaluationHistory,
    EvaluationResult,
    perplexity_from_loss,
)
from nova.training.report_validation import (
    EVALUATION_REPORT_VERSION,
)
from scripts import evaluate_nova


def make_result(
    checkpoint_step: int = 10,
    val_loss: float = 1.0,
) -> EvaluationResult:
    train_loss = 0.8

    return EvaluationResult(
        checkpoint="checkpoints/nova-lm.pt",
        checkpoint_step=checkpoint_step,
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


def make_report() -> dict:
    baseline = make_result(
        checkpoint_step=10,
        val_loss=1.0,
    )

    current = make_result(
        checkpoint_step=20,
        val_loss=0.9,
    )

    history = EvaluationHistory(
        [baseline]
    )

    regression = history.check_regression(
        current=current,
        tolerance=0.0,
    )

    return {
        "evaluation": current.to_dict(),
        "comparison": {
            "baseline": {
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
            },
            "change": -0.1,
            "change_percent": -10.0,
            "improved": True,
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
            "total_evaluations": 2,
            "generated_at_utc": (
                "2026-12-25T12:00:00+00:00"
            ),
        },
    }


def write_report(
    path: Path,
    report: dict,
) -> None:
    path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )


def test_validate_report_does_not_load_checkpoint(
    tmp_path: Path,
    monkeypatch,
    capsys,
):
    report_path = (
        tmp_path / "latest.json"
    )

    write_report(
        report_path,
        make_report(),
    )

    def fail_load_checkpoint(*args, **kwargs):
        raise AssertionError(
            "checkpoint must not be loaded"
        )

    monkeypatch.setattr(
        evaluate_nova,
        "load_checkpoint",
        fail_load_checkpoint,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_nova.py",
            "--validate-report",
            "--report",
            str(report_path),
        ],
    )

    evaluate_nova.main()

    output = capsys.readouterr().out

    assert (
        "Report validation: PASS"
        in output
    )

    assert "Evaluation: PASS" in output
    assert "Comparison: PASS" in output
    assert "Regression: PASS" in output
    assert "Metadata: PASS" in output


def test_validate_report_fails_for_invalid_report(
    tmp_path: Path,
    monkeypatch,
    capsys,
):
    report_path = (
        tmp_path / "latest.json"
    )

    report = make_report()

    report["metadata"][
        "report_version"
    ] = 999

    write_report(
        report_path,
        report,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_nova.py",
            "--validate-report",
            "--report",
            str(report_path),
        ],
    )

    with pytest.raises(
        SystemExit
    ) as exc_info:
        evaluate_nova.main()

    assert exc_info.value.code == 1

    output = capsys.readouterr().out

    assert "Metadata: FAIL" in output
    assert (
        "Report validation: FAIL"
        in output
    )


def test_validate_report_fails_for_missing_file(
    tmp_path: Path,
    monkeypatch,
    capsys,
):
    report_path = (
        tmp_path / "missing.json"
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_nova.py",
            "--validate-report",
            "--report",
            str(report_path),
        ],
    )

    with pytest.raises(
        SystemExit
    ) as exc_info:
        evaluate_nova.main()

    assert exc_info.value.code == 1

    output = capsys.readouterr().out

    assert "Report: FAIL" in output
    assert "Unable to read report" in output


def test_validate_report_fails_for_invalid_json(
    tmp_path: Path,
    monkeypatch,
    capsys,
):
    report_path = (
        tmp_path / "invalid.json"
    )

    report_path.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_nova.py",
            "--validate-report",
            "--report",
            str(report_path),
        ],
    )

    with pytest.raises(
        SystemExit
    ) as exc_info:
        evaluate_nova.main()

    assert exc_info.value.code == 1

    output = capsys.readouterr().out

    assert "Report: FAIL" in output
    assert "Invalid JSON" in output