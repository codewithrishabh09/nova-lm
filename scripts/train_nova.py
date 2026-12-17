import torch

from nova.config import NOVAConfig
from nova.data.language_dataset import LanguageModelDataset
from nova.data.split import train_val_split
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer
from nova.training.trainer import Trainer, TrainingConfig


DATA_PATH = "data/raw/tiny.txt"
CHECKPOINT_PATH = "checkpoints/nova-lm.pt"


def main() -> None:
    torch.manual_seed(42)

    with open(
        DATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        text = file.read()

    tokenizer = CharacterTokenizer(text)

    tokens = torch.tensor(
        tokenizer.encode(text),
        dtype=torch.long,
    )

    train_tokens, val_tokens = train_val_split(
        tokens,
        train_ratio=0.9,
    )

    block_size = 16

    train_dataset = LanguageModelDataset(
        tokens=train_tokens,
        block_size=block_size,
    )

    val_dataset = LanguageModelDataset(
        tokens=val_tokens,
        block_size=block_size,
    )

    model_config = NOVAConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    model = NOVALM(model_config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    training_config = TrainingConfig(
        max_steps=300,
        batch_size=2,
        learning_rate=3e-3,
        log_interval=25,
        gradient_clip=1.0,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        config=training_config,
        checkpoint_path=CHECKPOINT_PATH,
    )

    trainer.train()


if __name__ == "__main__":
    main()