from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_evaluate_script_imports() -> None:
    import scripts.evaluate_nova as evaluate_nova

    assert evaluate_nova.BLOCK_SIZE == 8
    assert evaluate_nova.TRAIN_RATIO == 0.8
    assert evaluate_nova.BATCH_SIZE == 2
    assert evaluate_nova.EVAL_BATCHES == 4
    assert evaluate_nova.EVALUATION_SEED == 42


def test_evaluate_script_checkpoint_path() -> None:
    import scripts.evaluate_nova as evaluate_nova

    assert (
        evaluate_nova.CHECKPOINT_PATH.name
        == "nova-lm.pt"
    )


def test_evaluate_script_data_path() -> None:
    import scripts.evaluate_nova as evaluate_nova

    assert (
        evaluate_nova.DATA_PATH.name
        == "tiny.txt"
    )


def test_evaluate_script_report_path() -> None:
    import scripts.evaluate_nova as evaluate_nova

    assert (
        evaluate_nova.REPORT_PATH.name
        == "latest.json"
    )


def test_evaluate_script_rejects_invalid_eval_batches(
    monkeypatch,
) -> None:
    import scripts.evaluate_nova as evaluate_nova

    class FakeArgs:
        eval_batches = 0
        seed = 42
        compare = False
        limit = evaluate_nova.DEFAULT_COMPARISON_LIMIT
        check_regression = False
        regression_tolerance = evaluate_nova.DEFAULT_REGRESSION_TOLERANCE

    monkeypatch.setattr(
        evaluate_nova.argparse.ArgumentParser,
        "parse_args",
        lambda self: FakeArgs(),
    )

    with pytest.raises(
        ValueError,
        match="eval-batches must be > 0",
    ):
        evaluate_nova.main()


def test_evaluate_script_rejects_negative_seed(
    monkeypatch,
) -> None:
    import scripts.evaluate_nova as evaluate_nova

    class FakeArgs:
        eval_batches = 4
        seed = -1
        compare = False
        limit = evaluate_nova.DEFAULT_COMPARISON_LIMIT
        check_regression = False
        regression_tolerance = evaluate_nova.DEFAULT_REGRESSION_TOLERANCE

    monkeypatch.setattr(
        evaluate_nova.argparse.ArgumentParser,
        "parse_args",
        lambda self: FakeArgs(),
    )

    with pytest.raises(
        ValueError,
        match="seed must be >= 0",
    ):
        evaluate_nova.main()


def _fail_load_checkpoint(*args, **kwargs):
    raise AssertionError(
        "load_checkpoint must not be called in comparison mode"
    )


def test_compare_mode_does_not_load_checkpoint(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    import scripts.evaluate_nova as evaluate_nova
    from nova.training.evaluation import (
        EvaluationHistory,
        EvaluationResult,
        perplexity_from_loss,
    )

    history_path = tmp_path / "history.json"

    result = EvaluationResult(
        checkpoint="checkpoints/test.pt",
        checkpoint_step=100,
        seed=42,
        batches=4,
        train_loss=2.2,
        train_perplexity=perplexity_from_loss(2.2),
        val_loss=2.0,
        val_perplexity=perplexity_from_loss(2.0),
    )

    history = EvaluationHistory([result])
    history.save(history_path)

    monkeypatch.setattr(
        evaluate_nova,
        "load_checkpoint",
        _fail_load_checkpoint,
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_nova.py",
            "--compare",
            "--history",
            str(history_path),
        ],
    )

    evaluate_nova.main()

    output = capsys.readouterr().out

    assert "NOVA-LM Evaluation Comparison" in output
    assert "100" in output
    assert "2.0000" in output


def test_compare_mode_respects_limit(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    import scripts.evaluate_nova as evaluate_nova
    from nova.training.evaluation import (
        EvaluationHistory,
        EvaluationResult,
        perplexity_from_loss,
    )

    history_path = tmp_path / "history.json"

    results = []

    for step, loss in [
        (100, 2.5),
        (200, 2.3),
        (300, 2.1),
    ]:
        results.append(
            EvaluationResult(
                checkpoint=f"checkpoint-{step}.pt",
                checkpoint_step=step,
                seed=42,
                batches=4,
                train_loss=loss + 0.2,
                train_perplexity=perplexity_from_loss(
                    loss + 0.2
                ),
                val_loss=loss,
                val_perplexity=perplexity_from_loss(
                    loss
                ),
            )
        )

    EvaluationHistory(results).save(history_path)

    monkeypatch.setattr(
        evaluate_nova,
        "load_checkpoint",
        _fail_load_checkpoint,
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_nova.py",
            "--compare",
            "--limit",
            "2",
            "--history",
            str(history_path),
        ],
    )

    evaluate_nova.main()

    output = capsys.readouterr().out

    assert "Evaluations shown: 2" in output
    assert "200" in output
    assert "300" in output

    # Check table rows, not substrings: "2.1000" contains "100".
    rows = [line.strip() for line in output.splitlines()]
    assert not any(row.startswith("100") for row in rows)


def test_compare_mode_works_without_history_file(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    import scripts.evaluate_nova as evaluate_nova

    history_path = tmp_path / "missing-history.json"

    monkeypatch.setattr(
        evaluate_nova,
        "load_checkpoint",
        _fail_load_checkpoint,
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_nova.py",
            "--compare",
            "--history",
            str(history_path),
        ],
    )

    evaluate_nova.main()

    output = capsys.readouterr().out

    assert "No evaluation history found." in output


def test_compare_mode_rejects_invalid_limit(
    monkeypatch,
) -> None:
    import scripts.evaluate_nova as evaluate_nova

    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_nova.py",
            "--compare",
            "--limit",
            "0",
        ],
    )

    with pytest.raises(
        ValueError,
        match="limit must be > 0",
    ):
        evaluate_nova.main()


def test_regression_tolerance_default_is_zero() -> None:
    import scripts.evaluate_nova as evaluate_nova

    assert (
        evaluate_nova.DEFAULT_REGRESSION_TOLERANCE
        == 0.0
    )


def test_check_regression_flag_is_available(
    monkeypatch,
    tmp_path,
) -> None:
    import scripts.evaluate_nova as evaluate_nova

    # Use an isolated, missing history file so the test does not
    # depend on the real evaluation history in experiments/.
    history_path = tmp_path / "missing-history.json"

    monkeypatch.setattr(
        evaluate_nova,
        "load_checkpoint",
        _fail_load_checkpoint,
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_nova.py",
            "--compare",
            "--check-regression",
            "--history",
            str(history_path),
        ],
    )

    # Comparison mode does not evaluate a checkpoint.
    # The flag is accepted by argparse.
    evaluate_nova.main()


def test_negative_regression_tolerance_is_rejected(
    monkeypatch,
) -> None:
    import scripts.evaluate_nova as evaluate_nova

    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_nova.py",
            "--compare",
            "--regression-tolerance",
            "-0.01",
        ],
    )

    with pytest.raises(
        ValueError,
        match="regression-tolerance must be >= 0",
    ):
        evaluate_nova.main()