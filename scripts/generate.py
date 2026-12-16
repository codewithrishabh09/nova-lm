import argparse

from nova.inference.generator import generate_text
from nova.training.checkpoint import load_checkpoint


CHECKPOINT_PATH = "checkpoints/nova-lm.pt"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate text with NOVA-LM"
    )

    parser.add_argument(
        "--prompt",
        required=True,
        help="Text prompt",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    model, _, metadata, tokenizer = load_checkpoint(
        CHECKPOINT_PATH
    )

    print(
        f"Checkpoint step: {metadata['step']}"
    )

    print()
    print(
        generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    )


if __name__ == "__main__":
    main()