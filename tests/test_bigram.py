import torch

from nova.model.bigram import BigramLanguageModel


def test_bigram_output_shape():
    vocab_size = 10

    model = BigramLanguageModel(vocab_size)

    x = torch.randint(
        0,
        vocab_size,
        (2, 8),
    )

    logits, loss = model(x)

    assert logits.shape == (2, 8, vocab_size)
    assert loss is None


def test_bigram_loss():
    vocab_size = 10

    model = BigramLanguageModel(vocab_size)

    x = torch.randint(
        0,
        vocab_size,
        (2, 8),
    )

    targets = torch.randint(
        0,
        vocab_size,
        (2, 8),
    )

    logits, loss = model(
        x,
        targets,
    )

    assert logits.shape == (2, 8, vocab_size)
    assert loss is not None
    assert torch.isfinite(loss)


def test_bigram_generation():
    vocab_size = 10

    model = BigramLanguageModel(vocab_size)

    context = torch.zeros(
        (1, 1),
        dtype=torch.long,
    )

    generated = model.generate(
        context,
        max_new_tokens=10,
    )

    assert generated.shape == (1, 11)