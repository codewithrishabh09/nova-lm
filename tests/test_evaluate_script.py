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