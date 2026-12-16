from __future__ import annotations

from typing import Iterable


class CharacterTokenizer:
    def __init__(self, text: str) -> None:
        if not text:
            raise ValueError("text must not be empty")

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
        unknown = [
            character
            for character in text
            if character not in self.stoi
        ]

        if unknown:
            raise ValueError(
                f"Unknown characters: {unknown}"
            )

        return [
            self.stoi[character]
            for character in text
        ]

    def decode(self, tokens: Iterable[int]) -> str:
        decoded = []

        for token in tokens:
            if token not in self.itos:
                raise ValueError(
                    f"Unknown token id: {token}"
                )

            decoded.append(
                self.itos[token]
            )

        return "".join(decoded)

    def to_dict(self) -> dict:
        return {
            "stoi": self.stoi,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict,
    ) -> "CharacterTokenizer":
        tokenizer = cls.__new__(cls)

        tokenizer.stoi = {
            str(character): int(index)
            for character, index in data["stoi"].items()
        }

        tokenizer.itos = {
            index: character
            for character, index in tokenizer.stoi.items()
        }

        return tokenizer