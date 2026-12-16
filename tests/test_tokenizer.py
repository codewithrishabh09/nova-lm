import pytest

from nova.tokenizer.character import CharacterTokenizer


def test_encode_decode_round_trip():
    text = "hello world"

    tokenizer = CharacterTokenizer(text)

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_vocab_size():
    text = "aabbcc"

    tokenizer = CharacterTokenizer(text)

    assert tokenizer.vocab_size == 3


def test_unknown_character():
    tokenizer = CharacterTokenizer("abc")

    with pytest.raises(ValueError):
        tokenizer.encode("abcd")


def test_unknown_token():
    tokenizer = CharacterTokenizer("abc")

    with pytest.raises(ValueError):
        tokenizer.decode([999])
    
def test_tokenizer_serialization() -> None:
    text = "hello world"

    tokenizer = CharacterTokenizer(text)

    data = tokenizer.to_dict()

    restored = CharacterTokenizer.from_dict(data)

    assert restored.vocab_size == tokenizer.vocab_size
    assert restored.stoi == tokenizer.stoi
    assert restored.itos == tokenizer.itos


def test_restored_tokenizer_encodes_same_text() -> None:
    text = "hello world"

    tokenizer = CharacterTokenizer(text)

    restored = CharacterTokenizer.from_dict(
        tokenizer.to_dict()
    )

    assert restored.encode(text) == tokenizer.encode(text)