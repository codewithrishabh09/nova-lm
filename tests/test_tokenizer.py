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