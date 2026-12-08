class CharacterTokenizer:
    """Simple character-level tokenizer."""

    def __init__(self, text: str) -> None:
        characters = sorted(set(text))

        self.stoi = {
            character: index
            for index, character in enumerate(characters)
        }

        self.itos = {
            index: character
            for character, index in self.stoi.items()
        }

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs."""

        unknown = set(text) - set(self.stoi)

        if unknown:
            raise ValueError(
                f"Unknown characters encountered: {sorted(unknown)}"
            )

        return [
            self.stoi[character]
            for character in text
        ]

    def decode(self, tokens: list[int]) -> str:
        """Convert token IDs back into text."""

        unknown = [
            token
            for token in tokens
            if token not in self.itos
        ]

        if unknown:
            raise ValueError(
                f"Unknown token IDs encountered: {unknown}"
            )

        return "".join(
            self.itos[token]
            for token in tokens
        )