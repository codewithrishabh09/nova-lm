import math

import pytest
import torch

from nova.training.scheduler import LearningRateScheduler


def create_optimizer(
    learning_rate: float = 3e-3,
) -> torch.optim.Optimizer:
    parameter = torch.nn.Parameter(
        torch.tensor(1.0)
    )

    return torch.optim.AdamW(
        [parameter],
        lr=learning_rate,
    )


def test_warmup_starts_at_zero() -> None:
    optimizer = create_optimizer()

    scheduler = LearningRateScheduler(
        optimizer=optimizer,
        max_steps=100,
        warmup_steps=10,
        min_learning_rate=3e-4,
    )

    assert optimizer.param_groups[0]["lr"] == 0.0


def test_warmup_increases_learning_rate() -> None:
    optimizer = create_optimizer()

    scheduler = LearningRateScheduler(
        optimizer=optimizer,
        max_steps=100,
        warmup_steps=10,
        min_learning_rate=3e-4,
    )

    lr_1 = scheduler.step(1)
    lr_5 = scheduler.step(5)
    lr_10 = scheduler.step(10)

    assert lr_1 < lr_5 < lr_10
    assert math.isclose(
        lr_10,
        3e-3,
        rel_tol=1e-6,
    )


def test_cosine_decay_reduces_learning_rate() -> None:
    optimizer = create_optimizer()

    scheduler = LearningRateScheduler(
        optimizer=optimizer,
        max_steps=100,
        warmup_steps=10,
        min_learning_rate=3e-4,
    )

    scheduler.step(10)

    lr_25 = scheduler.step(25)
    lr_50 = scheduler.step(50)
    lr_75 = scheduler.step(75)
    lr_100 = scheduler.step(100)

    assert lr_25 > lr_50 > lr_75
    assert math.isclose(
        lr_100,
        3e-4,
        rel_tol=1e-6,
    )


def test_learning_rate_never_goes_below_minimum_after_warmup() -> None:
    optimizer = create_optimizer()

    scheduler = LearningRateScheduler(
        optimizer=optimizer,
        max_steps=20,
        warmup_steps=5,
        min_learning_rate=3e-4,
    )

    for step in range(
        scheduler.warmup_steps,
        scheduler.max_steps + 1,
    ):
        learning_rate = scheduler.step(step)

        assert learning_rate >= 3e-4


def test_zero_warmup_is_supported() -> None:
    optimizer = create_optimizer()

    scheduler = LearningRateScheduler(
        optimizer=optimizer,
        max_steps=100,
        warmup_steps=0,
        min_learning_rate=3e-4,
    )

    learning_rate = scheduler.step(1)

    assert learning_rate < 3e-3
    assert learning_rate > 3e-4


def test_scheduler_state_can_be_restored() -> None:
    optimizer = create_optimizer()

    scheduler = LearningRateScheduler(
        optimizer=optimizer,
        max_steps=100,
        warmup_steps=10,
        min_learning_rate=3e-4,
    )

    scheduler.step(40)

    state = scheduler.state_dict()

    new_optimizer = create_optimizer()

    restored = LearningRateScheduler(
        optimizer=new_optimizer,
        max_steps=100,
        warmup_steps=10,
        min_learning_rate=3e-4,
    )

    restored.load_state_dict(state)

    assert restored.last_step == 40
    assert restored.get_last_lr() == (
        scheduler.get_last_lr()
    )


def test_invalid_max_steps_is_rejected() -> None:
    optimizer = create_optimizer()

    with pytest.raises(ValueError):
        LearningRateScheduler(
            optimizer=optimizer,
            max_steps=0,
        )


def test_invalid_warmup_is_rejected() -> None:
    optimizer = create_optimizer()

    with pytest.raises(ValueError):
        LearningRateScheduler(
            optimizer=optimizer,
            max_steps=10,
            warmup_steps=11,
        )


def test_invalid_minimum_learning_rate_is_rejected() -> None:
    optimizer = create_optimizer()

    with pytest.raises(ValueError):
        LearningRateScheduler(
            optimizer=optimizer,
            max_steps=10,
            min_learning_rate=4e-3,
        )
