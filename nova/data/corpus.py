import re


def prepare_corpus(text: str) -> str:
    """
    Prepare raw text for NOVA-LM training.

    The preparation is intentionally lightweight:
    - validates the input
    - normalizes line endings
    - removes trailing whitespace from each line
    - removes excessive blank lines
    - strips leading/trailing whitespace
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not text.strip():
        raise ValueError("text must not be empty")

    # Normalize different operating-system line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove trailing whitespace from every line.
    lines = [line.rstrip() for line in text.split("\n")]

    # Remove excessive blank lines while preserving normal line breaks.
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove unnecessary whitespace at corpus boundaries.
    text = text.strip()

    if not text:
        raise ValueError("prepared corpus must not be empty")

    return text