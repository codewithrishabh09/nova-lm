from pathlib import Path

from nova.data.loader import create_dataloader
from nova.tokenizer.character import CharacterTokenizer


DATA_PATH = Path("data/raw/tiny.txt")


def main() -> None:
    text = DATA_PATH.read_text(
        encoding="utf-8",
    )

    tokenizer = CharacterTokenizer(text)

    token_ids = tokenizer.encode(text)

    dataloader = create_dataloader(
        token_ids=token_ids,
        block_size=8,
        batch_size=2,
    )

    x, y = next(iter(dataloader))

    print("=" * 50)
    print("NOVA-LM DATA PIPELINE")
    print("=" * 50)

    print(f"Text length : {len(text)}")
    print(f"Vocab size  : {tokenizer.vocab_size}")
    print(f"Token count : {len(token_ids)}")
    print(f"X shape     : {tuple(x.shape)}")
    print(f"Y shape     : {tuple(y.shape)}")

    print()
    print("First input:")
    print(x[0].tolist())

    print()
    print("First target:")
    print(y[0].tolist())


if __name__ == "__main__":
    main()