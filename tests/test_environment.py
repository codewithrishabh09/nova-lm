import torch


def test_pytorch_available():
    assert torch.__version__


def test_tensor_operations():
    x = torch.tensor([1, 2, 3])
    y = torch.tensor([4, 5, 6])

    result = x + y

    assert result.tolist() == [5, 7, 9]