import torch

from nova.inference.sampling import sample_next_token
from nova.model.nova_lm import NOVALM
from nova.tokenizer.character import CharacterTokenizer


@torch.no_grad()
def generate_text(
    model: NOVALM,
    tokenizer: CharacterTokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> str:
    if max_new_tokens < 0:
        raise ValueError(
            "max_new_tokens must be non-negative"
        )

    model.eval()

    input_ids = tokenizer.encode(prompt)

    if not input_ids:
        raise ValueError(
            "prompt must not be empty"
        )

    generated = torch.tensor(
        [input_ids],
        dtype=torch.long,
    )

    for _ in range(max_new_tokens):
        context = generated[
            :, -model.config.block_size:
        ]

        logits, _ = model(context)

        next_token_logits = logits[:, -1, :]

        next_token = sample_next_token(
            next_token_logits,
            temperature=temperature,
            top_k=top_k,
        )

        generated = torch.cat(
            (
                generated,
                next_token,
            ),
            dim=1,
        )

    return tokenizer.decode(
        generated[0].tolist()
    )