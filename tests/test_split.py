import pytest
import torch

from nova.data.split import train_val_split


def test_train_val_split() -> None:
    tokens = torch.arange(100)

    train, validation = train_val_split(
        tokens,
        train_ratio=0.8,
    )

    assert len(train) == 80
    assert len(validation) == 20

    assert torch.equal(
        train,
        torch.arange(80),
    )

    assert torch.equal(
        validation,
        torch.arange(80, 100),
    )


def test_split_preserves_order() -> None:
    tokens = torch.tensor([1, 2, 3, 4, 5, 6])

    train, validation = train_val_split(
        tokens,
        train_ratio=0.5,
    )

    assert train.tolist() == [1, 2, 3]
    assert validation.tolist() == [4, 5, 6]


def test_split_requires_1d_tensor() -> None:
    tokens = torch.ones(2, 5)

    with pytest.raises(ValueError):
        train_val_split(tokens)


def test_split_rejects_invalid_ratio() -> None:
    tokens = torch.arange(10)

    with pytest.raises(ValueError):
        train_val_split(tokens, 0.0)

    with pytest.raises(ValueError):
        train_val_split(tokens, 1.0)

    with pytest.raises(ValueError):
        train_val_split(tokens, 1.5)