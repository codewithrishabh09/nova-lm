import json

import pytest

from nova.training.evaluation import (
    EvaluationHistory,
    EvaluationResult,
    perplexity_from_loss,
)


def make_result(
    checkpoint: str,
    checkpoint_step: int,
    val_loss: float,
    seed: int = 42,
    batches: int = 4,
) -> EvaluationResult:
    train_loss = val_loss + 0.1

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


def test_evaluation_result_validates_perplexity() -> None:
    result = make_result(
        "checkpoint.pt",
        100,
        1.5,
    )

    assert result.val_perplexity == pytest.approx(
        perplexity_from_loss(1.5)
    )


def test_evaluation_result_rejects_negative_seed() -> None:
    with pytest.raises(
        ValueError,
        match="seed must be >= 0",
    ):
        make_result(
            "checkpoint.pt",
            100,
            1.5,
            seed=-1,
        )


def test_evaluation_result_rejects_invalid_batches() -> None:
    with pytest.raises(
        ValueError,
        match="batches must be > 0",
    ):
        make_result(
            "checkpoint.pt",
            100,
            1.5,
            batches=0,
        )


def test_history_add_and_latest() -> None:
    history = EvaluationHistory()

    first = make_result(
        "checkpoint-a.pt",
        100,
        2.0,
    )

    second = make_result(
        "checkpoint-b.pt",
        200,
        1.5,
    )

    history.add(first)
    history.add(second)

    assert len(history.results) == 2
    assert history.latest == second


def test_history_best_validation() -> None:
    history = EvaluationHistory()

    history.add(
        make_result(
            "checkpoint-a.pt",
            100,
            2.0,
        )
    )

    history.add(
        make_result(
            "checkpoint-b.pt",
            200,
            1.25,
        )
    )

    history.add(
        make_result(
            "checkpoint-c.pt",
            300,
            1.5,
        )
    )

    assert (
        history.best_validation.checkpoint_step
        == 200
    )

    assert (
        history.best_validation.val_loss
        == pytest.approx(1.25)
    )


def test_history_best_perplexity() -> None:
    history = EvaluationHistory()

    history.add(
        make_result(
            "checkpoint-a.pt",
            100,
            2.0,
        )
    )

    history.add(
        make_result(
            "checkpoint-b.pt",
            200,
            1.25,
        )
    )

    best = history.best_perplexity

    assert best is not None
    assert best.checkpoint_step == 200


def test_history_replaces_same_evaluation_configuration() -> None:
    history = EvaluationHistory()

    first = make_result(
        "checkpoint.pt",
        100,
        2.0,
        seed=42,
        batches=4,
    )

    second = make_result(
        "checkpoint.pt",
        100,
        1.5,
        seed=42,
        batches=4,
    )

    history.add(first)
    history.add(second)

    assert len(history.results) == 1
    assert (
        history.latest.val_loss
        == pytest.approx(1.5)
    )


def test_history_save_and_load(tmp_path) -> None:
    path = tmp_path / "history.json"

    history = EvaluationHistory()

    history.add(
        make_result(
            "checkpoint.pt",
            100,
            1.5,
        )
    )

    history.save(path)

    loaded = EvaluationHistory.load(path)

    assert len(loaded.results) == 1
    assert (
        loaded.latest.checkpoint_step
        == 100
    )
    assert (
        loaded.latest.val_loss
        == pytest.approx(1.5)
    )


def test_history_missing_file_returns_empty(tmp_path) -> None:
    history = EvaluationHistory.load(
        tmp_path / "missing.json"
    )

    assert history.results == []
    assert history.latest is None


def test_history_rejects_invalid_json(tmp_path) -> None:
    path = tmp_path / "history.json"

    path.write_text(
        "{invalid",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Invalid evaluation history JSON",
    ):
        EvaluationHistory.load(path)


def test_history_rejects_missing_results(tmp_path) -> None:
    path = tmp_path / "history.json"

    path.write_text(
        json.dumps({"wrong": []}),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="evaluation history must contain",
    ):
        EvaluationHistory.load(path)