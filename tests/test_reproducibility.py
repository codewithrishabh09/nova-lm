import pytest
import torch

from nova.utils.reproducibility import set_seed


def test_set_seed_reproduces_random_numbers() -> None:
    set_seed(42)

    first = torch.randn(5)

    set_seed(42)

    second = torch.randn(5)

    assert torch.equal(
        first,
        second,
    )


def test_negative_seed_fails() -> None:
    with pytest.raises(ValueError):
        set_seed(-1)