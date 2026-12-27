import argparse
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
        help="Compare this evaluation with the previous run",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of previous evaluations to compare",
    )

    args = parser.parse_args()

    if args.eval_batches <= 0:
        raise ValueError(
            "eval-batches must be > 0"
        )

    if args.seed < 0:
        raise ValueError(
            "seed must be >= 0"
        )

    if args.limit <= 0:
        raise ValueError(
            "limit must be > 0"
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

    history = EvaluationHistory.load(
        args.history
    )
    previous_results = list(history.results)
    previous_result = history.latest

    history.add(result)
    history.save(args.history)

    args.report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.report.write_text(
        __import__("json").dumps(
            result.to_dict(),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = history.summary()

    if args.compare:
        print()
        print("Evaluation Comparison")
        print("---------------------")

        if previous_result is None:
            print(
                "No previous evaluation is available for comparison."
            )
        else:
            recent_results = previous_results[-args.limit:]
            print(
                f"Comparing with the most recent "
                f"{len(recent_results)} previous evaluation(s):"
            )
            for previous in recent_results:
                print(
                    f"step={previous.checkpoint_step}, "
                    f"seed={previous.seed}, batches={previous.batches}, "
                    f"val_loss={previous.val_loss:.4f} "
                    f"(change {result.val_loss - previous.val_loss:+.4f}), "
                    f"val_perplexity={previous.val_perplexity:.4f} "
                    "(change "
                    f"{result.val_perplexity - previous.val_perplexity:+.4f})"
                )
            print(
                "Current: "
                f"step={result.checkpoint_step}, "
                f"val_loss={result.val_loss:.4f}, "
                f"val_perplexity={result.val_perplexity:.4f}"
            )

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


if __name__ == "__main__":
    main()