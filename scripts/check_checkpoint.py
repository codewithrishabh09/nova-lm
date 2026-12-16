from nova.training.checkpoint import load_checkpoint


CHECKPOINT_PATH = "checkpoints/nova-lm.pt"


def main() -> None:
    model, optimizer, metadata = load_checkpoint(
        CHECKPOINT_PATH
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Checkpoint loaded successfully.")
    print(f"Parameters : {parameter_count:,}")
    print(f"Step       : {metadata['step']}")
    print(
        f"Train loss : "
        f"{metadata['train_loss']:.4f}"
    )
    print(
        f"Val loss   : "
        f"{metadata['val_loss']:.4f}"
    )
    print(
        f"Optimizer  : "
        f"{type(optimizer).__name__}"
    )


if __name__ == "__main__":
    main()