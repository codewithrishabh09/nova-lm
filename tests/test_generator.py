import torch

from nova.config import NOVAConfig
from nova.inference.generator import generate_text
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer


def create_test_model() -> tuple[
    NOVALM,
    CharacterTokenizer,
]:
    tokenizer = CharacterTokenizer(
        "hello world"
    )

    config = NOVAConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=16,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    model = NOVALM(config)

    return model, tokenizer


def test_generate_text() -> None:
    torch.manual_seed(42)

    model, tokenizer = create_test_model()

    output = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt="hello",
        max_new_tokens=5,
    )

    assert output.startswith("hello")
    assert len(output) == 10


def test_generate_text_with_top_k() -> None:
    torch.manual_seed(42)

    model, tokenizer = create_test_model()

    output = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt="hello",
        max_new_tokens=5,
        top_k=3,
    )

    assert output.startswith("hello")


def test_empty_prompt_fails() -> None:
    model, tokenizer = create_test_model()

    try:
        generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt="",
        )
        assert False
    except ValueError:
        assert True