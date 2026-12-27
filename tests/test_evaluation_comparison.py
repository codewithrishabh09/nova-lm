import json

import pytest

from nova.training.evaluation import (
    EvaluationHistory,
    EvaluationResult,
    perplexity_from_loss,
)


def make_result(
    step: int,
    val_loss: float,
    seed: int = 42,
    batches: int = 4,
) -> EvaluationResult:
    return EvaluationResult(
        checkpoint=f"checkpoint-{step}.pt",
        checkpoint_step=step,
        seed=seed,
        batches=batches,
        train_loss=val_loss + 0.2,
        train_perplexity=perplexity_from_loss(
            val_loss + 0.2
        ),
        val_loss=val_loss,
        val_perplexity=perplexity_from_loss(
            val_loss
        ),
    )


def test_compare_returns_all_results() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.4),
            make_result(200, 2.2),
            make_result(300, 2.0),
        ]
    )

    results = history.compare()

    assert [result.checkpoint_step for result in results] == [
        100,
        200,
        300,
    ]


def test_compare_returns_latest_results_with_limit() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.4),
            make_result(200, 2.2),
            make_result(300, 2.0),
            make_result(400, 1.8),
        ]
    )

    results = history.compare(limit=2)

    assert [result.checkpoint_step for result in results] == [
        300,
        400,
    ]


def test_compare_does_not_mutate_history() -> None:
    history = EvaluationHistory(
        [
            make_result(100, 2.4),
            make_result(200, 2.2),
            make_result(300, 2.0),
        ]
    )

    results = history.compare(limit=2)

    assert len(results) == 2
    assert len(history.results) == 3


def test_compare_empty_history_returns_empty_list() -> None:
    history = EvaluationHistory()

    assert history.compare() == []


def test_compare_rejects_zero_limit() -> None:
    history = EvaluationHistory()

    with pytest.raises(
        ValueError,
        match="limit must be > 0",
    ):
        history.compare(limit=0)


def test_compare_rejects_negative_limit() -> None:
    history = EvaluationHistory()

    with pytest.raises(
        ValueError,
        match="limit must be > 0",
    ):
        history.compare(limit=-1)


def test_compare_preserves_duplicate_configuration_results() -> None:
    first = make_result(
        step=100,
        val_loss=2.4,
        seed=42,
        batches=4,
    )

    second = make_result(
        step=200,
        val_loss=2.1,
        seed=7,
        batches=8,
    )

    history = EvaluationHistory(
        [
            first,
            second,
        ]
    )

    results = history.compare()

    assert len(results) == 2
    assert results[0] == first
    assert results[1] == second


def test_history_round_trip_preserves_comparison_results(
    tmp_path,
) -> None:
    history_path = tmp_path / "history.json"

    history = EvaluationHistory(
        [
            make_result(100, 2.4),
            make_result(200, 2.1),
        ]
    )

    history.save(history_path)

    loaded = EvaluationHistory.load(
        history_path
    )

    results = loaded.compare(limit=2)

    assert [
        result.checkpoint_step
        for result in results
    ] == [100, 200]

    assert (
        loaded.best_validation.checkpoint_step
        == 200
    )


def test_compare_history_file_contains_results(
    tmp_path,
) -> None:
    history_path = tmp_path / "history.json"

    history = EvaluationHistory(
        [
            make_result(100, 2.4),
            make_result(200, 2.1),
        ]
    )

    history.save(history_path)

    data = json.loads(
        history_path.read_text(
            encoding="utf-8"
        )
    )

    assert "results" in data
    assert len(data["results"]) == 2