import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from nova.training.evaluation import EvaluationResult


EVALUATION_REPORT_VERSION = 1


@dataclass(frozen=True)
class ReportValidationResult:
    """Result of validating a persisted NOVA-LM evaluation report."""

    report_version: int | None
    section_errors: dict[str, tuple[str, ...]]

    @property
    def valid(self) -> bool:
        return all(
            not errors
            for errors in self.section_errors.values()
        )

    @property
    def errors(self) -> tuple[str, ...]:
        messages: list[str] = []

        for section, section_errors in (
            self.section_errors.items()
        ):
            for error in section_errors:
                messages.append(
                    f"{section}: {error}"
                )

        return tuple(messages)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
    )


def _is_int(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
    )


def _is_finite_number(value: Any) -> bool:
    return (
        _is_number(value)
        and math.isfinite(float(value))
    )


def _matches(
    actual: Any,
    expected: float,
) -> bool:
    if not _is_finite_number(actual):
        return False

    return math.isclose(
        float(actual),
        expected,
        rel_tol=1e-9,
        abs_tol=1e-12,
    )


def _validate_baseline(
    baseline: Any,
    errors: list[str],
) -> None:
    if not isinstance(baseline, dict):
        errors.append(
            "baseline must be an object or null"
        )
        return

    required = {
        "checkpoint",
        "checkpoint_step",
        "seed",
        "batches",
        "val_loss",
        "val_perplexity",
    }

    missing = sorted(
        required - set(baseline)
    )

    if missing:
        errors.append(
            "baseline is missing fields: "
            + ", ".join(missing)
        )

    checkpoint = baseline.get("checkpoint")

    if not isinstance(checkpoint, str) or not checkpoint:
        errors.append(
            "baseline.checkpoint must be a non-empty string"
        )

    checkpoint_step = baseline.get(
        "checkpoint_step"
    )

    if not _is_int(checkpoint_step) or checkpoint_step < 0:
        errors.append(
            "baseline.checkpoint_step must be an integer >= 0"
        )

    seed = baseline.get("seed")

    if not _is_int(seed) or seed < 0:
        errors.append(
            "baseline.seed must be an integer >= 0"
        )

    batches = baseline.get("batches")

    if not _is_int(batches) or batches <= 0:
        errors.append(
            "baseline.batches must be an integer > 0"
        )

    val_loss = baseline.get("val_loss")

    if not _is_finite_number(val_loss) or float(val_loss) < 0:
        errors.append(
            "baseline.val_loss must be finite and >= 0"
        )

    val_perplexity = baseline.get(
        "val_perplexity"
    )

    if (
        not _is_finite_number(val_perplexity)
        or float(val_perplexity) < 1
    ):
        errors.append(
            "baseline.val_perplexity must be finite and >= 1"
        )

    if (
        _is_finite_number(val_loss)
        and float(val_loss) >= 0
        and _is_finite_number(val_perplexity)
        and float(val_perplexity) >= 1
    ):
        expected_perplexity = math.exp(
            float(val_loss)
        )

        if not _matches(
            val_perplexity,
            expected_perplexity,
        ):
            errors.append(
                "baseline.val_perplexity does not match "
                "exp(baseline.val_loss)"
            )


def _validate_percentage(
    value: Any,
    baseline_loss: float,
    current_loss: float,
    field_name: str,
    errors: list[str],
) -> None:
    if baseline_loss == 0.0:
        expected = (
            0.0
            if current_loss == 0.0
            else None
        )

        if value != expected:
            errors.append(
                f"{field_name} must be "
                f"{expected!r} when baseline loss is zero"
            )

        return

    if not _is_finite_number(value):
        errors.append(
            f"{field_name} must be finite"
        )
        return

    expected = (
        (current_loss - baseline_loss)
        / baseline_loss
    ) * 100.0

    if not _matches(value, expected):
        errors.append(
            f"{field_name} does not match "
            "the expected percentage change"
        )


def _validate_evaluation(
    report: dict[str, Any],
    errors: list[str],
) -> EvaluationResult | None:
    evaluation = report.get("evaluation")

    if not isinstance(evaluation, dict):
        errors.append(
            "evaluation must be an object"
        )
        return None

    try:
        return EvaluationResult.from_dict(
            evaluation
        )
    except (
        TypeError,
        ValueError,
        OverflowError,
    ) as exc:
        errors.append(
            f"invalid evaluation: {exc}"
        )
        return None


def _validate_comparison(
    report: dict[str, Any],
    result: EvaluationResult | None,
    errors: list[str],
) -> dict[str, Any] | None:
    comparison = report.get("comparison")

    if not isinstance(comparison, dict):
        errors.append(
            "comparison must be an object"
        )
        return None

    required = {
        "baseline",
        "change",
        "change_percent",
        "improved",
    }

    missing = sorted(
        required - set(comparison)
    )

    if missing:
        errors.append(
            "comparison is missing fields: "
            + ", ".join(missing)
        )

    baseline = comparison.get("baseline")
    change = comparison.get("change")
    change_percent = comparison.get(
        "change_percent"
    )
    improved = comparison.get("improved")

    if baseline is None:
        if change is not None:
            errors.append(
                "comparison.change must be null without a baseline"
            )

        if change_percent is not None:
            errors.append(
                "comparison.change_percent must be null "
                "without a baseline"
            )

        if improved is not None:
            errors.append(
                "comparison.improved must be null "
                "without a baseline"
            )

        return None

    baseline_errors: list[str] = []

    _validate_baseline(
        baseline=baseline,
        errors=baseline_errors,
    )

    errors.extend(
        f"comparison.{error}"
        for error in baseline_errors
    )

    if result is None:
        return baseline

    baseline_loss = baseline.get(
        "val_loss"
    )

    if not _is_finite_number(baseline_loss):
        return baseline

    baseline_loss = float(baseline_loss)

    expected_change = (
        result.val_loss - baseline_loss
    )

    if not _matches(
        change,
        expected_change,
    ):
        errors.append(
            "comparison.change does not match "
            "current loss minus baseline loss"
        )

    _validate_percentage(
        value=change_percent,
        baseline_loss=baseline_loss,
        current_loss=result.val_loss,
        field_name="comparison.change_percent",
        errors=errors,
    )

    if not isinstance(improved, bool):
        errors.append(
            "comparison.improved must be a boolean"
        )
    elif improved != (
        result.val_loss < baseline_loss
    ):
        errors.append(
            "comparison.improved is inconsistent "
            "with the validation losses"
        )

    return baseline


def _validate_regression(
    report: dict[str, Any],
    result: EvaluationResult | None,
    comparison_baseline: dict[str, Any] | None,
    errors: list[str],
) -> None:
    regression = report.get("regression")

    if not isinstance(regression, dict):
        errors.append(
            "regression must be an object"
        )
        return

    required = {
        "current_loss",
        "baseline_loss",
        "tolerance",
        "allowed_loss",
        "change",
        "change_percent",
        "regressed",
    }

    missing = sorted(
        required - set(regression)
    )

    if missing:
        errors.append(
            "regression is missing fields: "
            + ", ".join(missing)
        )

    current_loss = regression.get(
        "current_loss"
    )
    baseline_loss = regression.get(
        "baseline_loss"
    )
    tolerance = regression.get(
        "tolerance"
    )
    allowed_loss = regression.get(
        "allowed_loss"
    )
    change = regression.get("change")
    change_percent = regression.get(
        "change_percent"
    )
    regressed = regression.get(
        "regressed"
    )

    if result is not None:
        if not _matches(
            current_loss,
            result.val_loss,
        ):
            errors.append(
                "regression.current_loss does not match "
                "evaluation.val_loss"
            )

    if (
        not _is_finite_number(tolerance)
        or float(tolerance) < 0
    ):
        errors.append(
            "regression.tolerance must be finite and >= 0"
        )
        return

    tolerance = float(tolerance)

    if baseline_loss is None:
        if allowed_loss is not None:
            errors.append(
                "regression.allowed_loss must be null "
                "without a baseline"
            )

        if change is not None:
            errors.append(
                "regression.change must be null "
                "without a baseline"
            )

        if change_percent is not None:
            errors.append(
                "regression.change_percent must be null "
                "without a baseline"
            )

        if regressed is not False:
            errors.append(
                "regression.regressed must be false "
                "without a baseline"
            )

        return

    if (
        not _is_finite_number(baseline_loss)
        or float(baseline_loss) < 0
    ):
        errors.append(
            "regression.baseline_loss must be finite and >= 0"
        )
        return

    baseline_loss = float(baseline_loss)

    if comparison_baseline is not None:
        comparison_loss = comparison_baseline.get(
            "val_loss"
        )

        if (
            _is_finite_number(comparison_loss)
            and not _matches(
                baseline_loss,
                float(comparison_loss),
            )
        ):
            errors.append(
                "regression.baseline_loss does not match "
                "comparison.baseline.val_loss"
            )

    if not _is_finite_number(allowed_loss):
        errors.append(
            "regression.allowed_loss must be finite"
        )
    else:
        expected_allowed = (
            baseline_loss
            * (1.0 + tolerance)
        )

        if not _matches(
            allowed_loss,
            expected_allowed,
        ):
            errors.append(
                "regression.allowed_loss does not match "
                "baseline_loss * (1 + tolerance)"
            )

    if result is None:
        return

    expected_change = (
        result.val_loss - baseline_loss
    )

    if not _matches(
        change,
        expected_change,
    ):
        errors.append(
            "regression.change does not match "
            "current loss minus baseline loss"
        )

    _validate_percentage(
        value=change_percent,
        baseline_loss=baseline_loss,
        current_loss=result.val_loss,
        field_name="regression.change_percent",
        errors=errors,
    )

    if not isinstance(regressed, bool):
        errors.append(
            "regression.regressed must be a boolean"
        )
    else:
        expected_regressed = (
            result.val_loss
            > baseline_loss * (1.0 + tolerance)
        )

        if regressed != expected_regressed:
            errors.append(
                "regression.regressed is inconsistent "
                "with the regression threshold"
            )


def _validate_metadata(
    report: dict[str, Any],
    errors: list[str],
) -> int | None:
    metadata = report.get("metadata")

    if not isinstance(metadata, dict):
        errors.append(
            "metadata must be an object"
        )
        return None

    required = {
        "report_version",
        "total_evaluations",
        "generated_at_utc",
    }

    missing = sorted(
        required - set(metadata)
    )

    if missing:
        errors.append(
            "metadata is missing fields: "
            + ", ".join(missing)
        )

    report_version = metadata.get(
        "report_version"
    )

    if not _is_int(report_version):
        errors.append(
            "metadata.report_version must be an integer"
        )
    elif report_version != EVALUATION_REPORT_VERSION:
        errors.append(
            "metadata.report_version must be "
            f"{EVALUATION_REPORT_VERSION}"
        )

    total_evaluations = metadata.get(
        "total_evaluations"
    )

    if (
        not _is_int(total_evaluations)
        or total_evaluations < 1
    ):
        errors.append(
            "metadata.total_evaluations must be an integer >= 1"
        )

    generated_at_utc = metadata.get(
        "generated_at_utc"
    )

    if not isinstance(generated_at_utc, str):
        errors.append(
            "metadata.generated_at_utc must be a string"
        )
    else:
        try:
            timestamp = datetime.fromisoformat(
                generated_at_utc.replace(
                    "Z",
                    "+00:00",
                )
            )

            if timestamp.tzinfo is None:
                errors.append(
                    "metadata.generated_at_utc must include "
                    "timezone information"
                )
        except ValueError:
            errors.append(
                "metadata.generated_at_utc must be "
                "a valid ISO-8601 timestamp"
            )

    if _is_int(report_version):
        return report_version

    return None


def validate_evaluation_report(
    report: Any,
) -> ReportValidationResult:
    """Validate a persisted NOVA-LM evaluation report."""

    sections = (
        "evaluation",
        "comparison",
        "regression",
        "metadata",
    )

    section_errors: dict[
        str,
        list[str],
    ] = {
        section: []
        for section in sections
    }

    if not isinstance(report, dict):
        message = (
            "report must be a JSON object"
        )

        for section in sections:
            section_errors[section].append(
                message
            )

        return ReportValidationResult(
            report_version=None,
            section_errors={
                section: tuple(errors)
                for section, errors
                in section_errors.items()
            },
        )

    result = _validate_evaluation(
        report=report,
        errors=section_errors["evaluation"],
    )

    comparison_baseline = (
        _validate_comparison(
            report=report,
            result=result,
            errors=section_errors["comparison"],
        )
    )

    _validate_regression(
        report=report,
        result=result,
        comparison_baseline=comparison_baseline,
        errors=section_errors["regression"],
    )

    report_version = _validate_metadata(
        report=report,
        errors=section_errors["metadata"],
    )

    return ReportValidationResult(
        report_version=report_version,
        section_errors={
            section: tuple(errors)
            for section, errors
            in section_errors.items()
        },
    )