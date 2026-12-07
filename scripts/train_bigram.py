from pathlib import Path

import torch

from nova.model.bigram import BigramLanguageModel


DATA_PATH = Path("data/raw/tiny.txt")

BATCH_SIZE = 4
BLOCK_SIZE = 8
MAX_ITERS = 500
LEARNING_RATE = 0.01

torch.manual_seed(42)


def load_text() -> str:
    return DATA_PATH.read_text(encoding="utf-8")


def build_vocabulary(text: str) -> tuple[dict[str, int], dict[int, str]]:
    characters = sorted(set(text))

    stoi = {
        character: index
        for index, character in enumerate(characters)
    }

    itos = {
        index: character
        for character, index in stoi.items()
    }

    return stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[character] for character in text]


def decode(tokens: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[token] for token in tokens)


def get_batch(
    data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(
        0,
        len(data) - BLOCK_SIZE - 1,
        (BATCH_SIZE,),
    )

    x = torch.stack(
        [
            data[start : start + BLOCK_SIZE]
            for start in starts
        ]
    )

    y = torch.stack(
        [
            data[start + 1 : start + BLOCK_SIZE + 1]
            for start in starts
        ]
    )

    return x, y


def main() -> None:
    text = load_text()

    stoi, itos = build_vocabulary(text)

    encoded = encode(text, stoi)

    data = torch.tensor(
        encoded,
        dtype=torch.long,
    )

    model = BigramLanguageModel(
        vocab_size=len(stoi),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    print("=" * 50)
    print("NOVA-LM BIGRAM TRAINING")
    print("=" * 50)
    print(f"Characters : {len(text)}")
    print(f"Vocabulary : {len(stoi)}")
    print(f"Parameters : {sum(p.numel() for p in model.parameters())}")
    print()

    for step in range(MAX_ITERS):
        xb, yb = get_batch(data)

        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        optimizer.step()

        if step % 100 == 0:
            print(
                f"step={step:04d} "
                f"loss={loss.item():.4f}"
            )

    print()
    print("=" * 50)
    print("GENERATED TEXT")
    print("=" * 50)

    context = torch.zeros(
        (1, 1),
        dtype=torch.long,
    )

    generated = model.generate(
        context,
        max_new_tokens=200,
    )

    output = decode(
        generated[0].tolist(),
        itos,
    )

    print(output)


if __name__ == "__main__":
    main()