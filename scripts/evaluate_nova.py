import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import torch

from nova.data.corpus import prepare_corpus
from nova.data.language_dataset import LanguageModelDataset
from nova.data.split import train_val_split
from nova.training.checkpoint import load_checkpoint
from nova.training.evaluation import (
    EvaluationHistory,
    EvaluationResult,
    perplexity_from_loss,
)
from nova.training.trainer import Trainer, TrainingConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "nova-lm.pt"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tiny.txt"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "latest.json"
)

HISTORY_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "history.json"
)

BLOCK_SIZE = 8
TRAIN_RATIO = 0.8
BATCH_SIZE = 2
EVAL_BATCHES = 4
EVALUATION_SEED = 42
DEFAULT_COMPARISON_LIMIT = 5
DEFAULT_REGRESSION_TOLERANCE = 0.0


def print_comparison(
    history: EvaluationHistory,
    limit: int,
    history_path: Path,
) -> None:
    """Print evaluation history without loading a model."""

    results = history.compare(limit)

    print()
    print("NOVA-LM Evaluation Comparison")
    print("=============================")
    print()

    if not results:
        print("No evaluation history found.")
        print()
        print(f"History: {history_path}")
        return

    print(
        f"Evaluations shown: {len(results)}"
    )
    print()

    print(
        f"{'Step':<8}"
        f"{'Seed':<8}"
        f"{'Batches':<10}"
        f"{'Val Loss':<12}"
        f"{'Val PPL':<12}"
    )
    print("-" * 50)

    for result in results:
        print(
            f"{result.checkpoint_step:<8}"
            f"{result.seed:<8}"
            f"{result.batches:<10}"
            f"{result.val_loss:<12.4f}"
            f"{result.val_perplexity:<12.4f}"
        )

    best = history.best_validation

    if best is not None:
        print()
        print("Best Validation")
        print("---------------")
        print(
            f"Step:           "
            f"{best.checkpoint_step}"
        )
        print(
            f"Val Loss:       "
            f"{best.val_loss:.4f}"
        )
        print(
            f"Val Perplexity: "
            f"{best.val_perplexity:.4f}"
        )

    print()
    print(
        f"Total evaluations: "
        f"{len(history.results)}"
    )
    print(
        f"History: {history_path}"
    )


def _json_safe(value):
    """Replace inf/nan with None so the report is strict, valid JSON."""

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if isinstance(value, dict):
        return {
            key: _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    return value


def _regression_to_dict(regression_check) -> dict[str, object]:
    return {
        "current_loss": regression_check.current_loss,
        "baseline_loss": regression_check.baseline_loss,
        "tolerance": regression_check.tolerance,
        "allowed_loss": regression_check.allowed_loss,
        "change": regression_check.change,
        "change_percent": regression_check.change_percent,
        "regressed": regression_check.regressed,
    }


def _build_comparison(
    result: EvaluationResult,
    history: EvaluationHistory,
) -> dict[str, object]:
    best = history.best_validation

    if best is None:
        return {
            "baseline": None,
            "change": None,
            "change_percent": None,
            "improved": None,
        }

    change = result.val_loss - best.val_loss

    if best.val_loss == 0.0:
        if result.val_loss == 0.0:
            change_percent = 0.0
        else:
            change_percent = float("inf")
    else:
        change_percent = (
            change / best.val_loss
        ) * 100.0

    return {
        "baseline": {
            "checkpoint": best.checkpoint,
            "checkpoint_step": best.checkpoint_step,
            "seed": best.seed,
            "batches": best.batches,
            "val_loss": best.val_loss,
            "val_perplexity": best.val_perplexity,
        },
        "change": change,
        "change_percent": change_percent,
        "improved": result.val_loss < best.val_loss,
    }


def _build_evaluation_report(
    result: EvaluationResult,
    history: EvaluationHistory,
    regression_check,
) -> dict[str, object]:
    """
    Build the latest.json report.

    `history` must be the history BEFORE the current result is added,
    otherwise the current evaluation would become its own baseline.
    """

    return {
        "evaluation": result.to_dict(),
        "comparison": _build_comparison(
            result=result,
            history=history,
        ),
        "regression": _regression_to_dict(
            regression_check
        ),
        "metadata": {
            "report_version": 1,
            "total_evaluations": len(history.results) + 1,
            "generated_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained NOVA-LM checkpoint"
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_PATH,
        help="Path to NOVA-LM checkpoint",
    )

    parser.add_argument(
        "--eval-batches",
        type=int,
        default=EVAL_BATCHES,
        help="Number of batches used for evaluation",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=EVALUATION_SEED,
        help="Random seed used for deterministic evaluation",
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=REPORT_PATH,
        help="Path where the latest evaluation JSON is written",
    )

    parser.add_argument(
        "--history",
        type=Path,
        default=HISTORY_PATH,
        help="Path where evaluation history is written",
    )

    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare saved evaluation history without loading a checkpoint",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_COMPARISON_LIMIT,
        help="Maximum number of evaluations shown in comparison mode",
    )

    parser.add_argument(
        "--check-regression",
        action="store_true",
        help="Fail when the current evaluation regresses against the historical best",
    )

    parser.add_argument(
        "--regression-tolerance",
        type=float,
        default=DEFAULT_REGRESSION_TOLERANCE,
        help="Allowed relative validation-loss regression, e.g. 0.05 for 5%%",
    )

    args = parser.parse_args()

    # getattr keeps the FakeArgs-based tests working.
    regression_tolerance = getattr(
        args,
        "regression_tolerance",
        DEFAULT_REGRESSION_TOLERANCE,
    )

    if args.limit <= 0:
        raise ValueError(
            "limit must be > 0"
        )

    if regression_tolerance < 0.0:
        raise ValueError(
            "regression-tolerance must be >= 0"
        )

    if args.compare:
        history = EvaluationHistory.load(
            args.history
        )

        print_comparison(
            history=history,
            limit=args.limit,
            history_path=args.history,
        )
        return

    if args.eval_batches <= 0:
        raise ValueError(
            "eval-batches must be > 0"
        )

    if args.seed < 0:
        raise ValueError(
            "seed must be >= 0"
        )

    model, optimizer, metadata, tokenizer = (
        load_checkpoint(
            args.checkpoint
        )
    )

    if model.config.block_size != BLOCK_SIZE:
        raise ValueError(
            "Checkpoint block size does not match "
            f"evaluation block size: "
            f"{model.config.block_size} != {BLOCK_SIZE}"
        )

    raw_text = DATA_PATH.read_text(
        encoding="utf-8"
    )

    prepared_text = prepare_corpus(
        raw_text
    )

    tokens = torch.tensor(
        tokenizer.encode(prepared_text),
        dtype=torch.long,
    )

    train_tokens, val_tokens = (
        train_val_split(
            tokens,
            train_ratio=TRAIN_RATIO,
        )
    )

    train_dataset = LanguageModelDataset(
        train_tokens,
        block_size=BLOCK_SIZE,
    )

    val_dataset = LanguageModelDataset(
        val_tokens,
        block_size=BLOCK_SIZE,
    )

    config = TrainingConfig(
        max_steps=max(
            metadata["step"],
            1,
        ),
        batch_size=BATCH_SIZE,
        eval_batches=args.eval_batches,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        config=config,
    )

    train_loss = trainer.evaluate_dataset(
        train_dataset,
        args.eval_batches,
        evaluation_seed=args.seed,
    )

    val_loss = trainer.evaluate_dataset(
        val_dataset,
        args.eval_batches,
        evaluation_seed=args.seed,
    )

    result = EvaluationResult(
        checkpoint=str(args.checkpoint),
        checkpoint_step=metadata["step"],
        seed=args.seed,
        batches=args.eval_batches,
        train_loss=train_loss,
        train_perplexity=perplexity_from_loss(
            train_loss
        ),
        val_loss=val_loss,
        val_perplexity=perplexity_from_loss(
            val_loss
        ),
    )

    # Order matters: regression check and report are both built
    # against the OLD history, before the current result is added.
    history = EvaluationHistory.load(
        args.history
    )

    regression_check = history.check_regression(
        current=result,
        tolerance=regression_tolerance,
    )

    report = _build_evaluation_report(
        result=result,
        history=history,
        regression_check=regression_check,
    )

    history.add(result)
    history.save(args.history)

    args.report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.report.write_text(
        json.dumps(
            _json_safe(report),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = history.summary()

    print()
    print("NOVA-LM Evaluation")
    print("==================")
    print()

    print(
        f"Checkpoint: {args.checkpoint}"
    )

    print(
        f"Checkpoint step: "
        f"{result.checkpoint_step}"
    )

    print(
        f"Evaluation seed: "
        f"{result.seed}"
    )

    print(
        f"Evaluation batches: "
        f"{result.batches}"
    )

    print()
    print("Train")
    print("-----")

    print(
        f"Loss:       "
        f"{result.train_loss:.4f}"
    )

    print(
        f"Perplexity: "
        f"{result.train_perplexity:.4f}"
    )

    print()
    print("Validation")
    print("----------")

    print(
        f"Loss:       "
        f"{result.val_loss:.4f}"
    )

    print(
        f"Perplexity: "
        f"{result.val_perplexity:.4f}"
    )

    if args.check_regression:
        print()
        print("Regression Check")
        print("----------------")

        if regression_check.baseline_loss is None:
            print(
                "Status: PASS"
            )
            print(
                "No previous evaluation exists; "
                "regression check skipped."
            )
        else:
            print(
                f"Baseline val_loss: "
                f"{regression_check.baseline_loss:.4f}"
            )

            print(
                f"Allowed val_loss:   "
                f"{regression_check.allowed_loss:.4f}"
            )

            if regression_check.change is not None:
                print(
                    f"Change:             "
                    f"{regression_check.change:+.4f}"
                )

            if regression_check.change_percent is not None:
                print(
                    f"Change (%):        "
                    f"{regression_check.change_percent:+.2f}%"
                )

            if regression_check.regressed:
                print(
                    "Status: FAIL - evaluation regression detected"
                )
            else:
                print(
                    "Status: PASS - no evaluation regression detected"
                )

    print()
    print("Evaluation History")
    print("------------------")

    print(
        f"Total evaluations: "
        f"{summary['total_evaluations']}"
    )

    print(
        f"Best val_loss: "
        f"{summary['best_val_loss']:.4f}"
    )

    print(
        f"Best val_perplexity: "
        f"{summary['best_val_perplexity']:.4f}"
    )

    print()
    print(
        f"Latest report: {args.report}"
    )

    print(
        f"History: {args.history}"
    )

    if (
        args.check_regression
        and regression_check.regressed
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()