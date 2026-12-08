import torch

from nova.data.language_dataset import LanguageModelDataset


def test_dataset_length():
    tokens = [1, 2, 3, 4, 5]

    dataset = LanguageModelDataset(
        token_ids=tokens,
        block_size=3,
    )

    assert len(dataset) == 2


def test_dataset_input_target():
    tokens = [1, 2, 3, 4, 5]

    dataset = LanguageModelDataset(
        token_ids=tokens,
        block_size=3,
    )

    x, y = dataset[0]

    assert torch.equal(
        x,
        torch.tensor([1, 2, 3]),
    )

    assert torch.equal(
        y,
        torch.tensor([2, 3, 4]),
    )