import torch

from nova.config import NOVAConfig
from nova.model.nova_lm import NOVALM


def test_single_training_step() -> None:
    torch.manual_seed(42)

    config = NOVAConfig(
        vocab_size=21,
        block_size=16,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    model = NOVALM(config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    inputs = torch.randint(
        0,
        config.vocab_size,
        (2, 8),
    )

    targets = torch.randint(
        0,
        config.vocab_size,
        (2, 8),
    )

    optimizer.zero_grad()

    _, loss = model(
        inputs,
        targets,
    )

    assert loss is not None
    assert torch.isfinite(loss)

    loss.backward()

    optimizer.step()


def test_parameters_change_after_training_step() -> None:
    torch.manual_seed(42)

    config = NOVAConfig(
        vocab_size=21,
        block_size=16,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    model = NOVALM(config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    inputs = torch.randint(
        0,
        config.vocab_size,
        (2, 8),
    )

    targets = torch.randint(
        0,
        config.vocab_size,
        (2, 8),
    )

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    optimizer.zero_grad()

    _, loss = model(
        inputs,
        targets,
    )

    assert loss is not None

    loss.backward()
    optimizer.step()

    changed = False

    for name, parameter in model.named_parameters():
        if not torch.equal(before[name], parameter):
            changed = True
            break

    assert changed