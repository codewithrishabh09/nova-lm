import pytest

from nova.data.corpus import prepare_corpus


def test_prepare_corpus_normalizes_windows_line_endings():
    text = "hello\r\nworld\r\nlanguage model"

    result = prepare_corpus(text)

    assert result == "hello\nworld\nlanguage model"


def test_prepare_corpus_normalizes_old_mac_line_endings():
    text = "hello\rworld\rlanguage model"

    result = prepare_corpus(text)

    assert result == "hello\nworld\nlanguage model"


def test_prepare_corpus_removes_trailing_whitespace():
    text = "hello   \nworld\t\nlanguage model  "

    result = prepare_corpus(text)

    assert result == "hello\nworld\nlanguage model"


def test_prepare_corpus_removes_excessive_blank_lines():
    text = "hello\n\n\n\nworld"

    result = prepare_corpus(text)

    assert result == "hello\n\nworld"


def test_prepare_corpus_strips_outer_whitespace():
    text = "\n\n  hello world  \n\n"

    result = prepare_corpus(text)

    assert result == "hello world"


def test_prepare_corpus_preserves_normal_line_breaks():
    text = "hello\nworld\nlanguage model"

    result = prepare_corpus(text)

    assert result == text


def test_prepare_corpus_preserves_punctuation():
    text = "Hello, world!\nHow are you?"

    result = prepare_corpus(text)

    assert result == text


def test_prepare_corpus_preserves_character_case():
    text = "Hello WORLD\nMachine Learning"

    result = prepare_corpus(text)

    assert result == text


def test_prepare_corpus_rejects_non_string_input():
    with pytest.raises(TypeError, match="text must be a string"):
        prepare_corpus(123)


def test_prepare_corpus_rejects_empty_string():
    with pytest.raises(ValueError, match="text must not be empty"):
        prepare_corpus("")


def test_prepare_corpus_rejects_whitespace_only_input():
    with pytest.raises(ValueError, match="text must not be empty"):
        prepare_corpus("   \n\n   ")


def test_prepare_corpus_returns_string():
    result = prepare_corpus("hello world")

    assert isinstance(result, str)