from pathlib import Path

from nova.config import NOVAConfig
from nova.data.batching import sample_batch
from nova.data.corpus import prepare_corpus
from nova.data.language_dataset import LanguageModelDataset
from nova.data.split import train_val_split
from nova.tokenizer.character import CharacterTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "tiny.txt"


def main() -> None:
    print("Checking NOVA-LM data pipeline...")
    print()

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found: {DATA_PATH}"
        )

    raw_text = DATA_PATH.read_text(
        encoding="utf-8",
    )

    prepared_text = prepare_corpus(raw_text)

    print(f"Raw characters: {len(raw_text)}")
    print(f"Prepared characters: {len(prepared_text)}")

    tokenizer = CharacterTokenizer(prepared_text)

    tokens = tokenizer.encode(prepared_text)

    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Total tokens: {len(tokens)}")

    train_tokens, val_tokens = train_val_split(
        tokens,
        train_ratio=0.9,
    )

    print(f"Train tokens: {len(train_tokens)}")
    print(f"Validation tokens: {len(val_tokens)}")

    model_config = NOVAConfig(
        vocab_size=tokenizer.vocab_size,
    )

    train_dataset = LanguageModelDataset(
        train_tokens,
        block_size=model_config.block_size,
    )

    val_dataset = LanguageModelDataset(
        val_tokens,
        block_size=model_config.block_size,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    batch_size = 2

    train_inputs, train_targets = sample_batch(
        tokens=train_dataset.tokens,
        block_size=train_dataset.block_size,
        batch_size=batch_size,
    )

    val_inputs, val_targets = sample_batch(
        tokens=val_dataset.tokens,
        block_size=val_dataset.block_size,
        batch_size=batch_size,
    )

    print()
    print(f"Train batch inputs: {tuple(train_inputs.shape)}")
    print(f"Train batch targets: {tuple(train_targets.shape)}")
    print(f"Validation batch inputs: {tuple(val_inputs.shape)}")
    print(f"Validation batch targets: {tuple(val_targets.shape)}")

    expected_shape = (
        batch_size,
        model_config.block_size,
    )

    assert train_inputs.shape == expected_shape
    assert train_targets.shape == expected_shape

    assert val_inputs.shape == expected_shape
    assert val_targets.shape == expected_shape

    assert train_inputs.dtype == train_targets.dtype
    assert val_inputs.dtype == val_targets.dtype

    print()
    print("Data pipeline verification: PASSED")


if __name__ == "__main__":
    main()