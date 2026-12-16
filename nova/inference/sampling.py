import torch
import torch.nn.functional as F


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    if logits.ndim != 2:
        raise ValueError(
            "logits must have shape (batch, vocab)"
        )

    if temperature <= 0:
        raise ValueError(
            "temperature must be positive"
        )

    if top_k is not None and top_k <= 0:
        raise ValueError(
            "top_k must be positive"
        )

    logits = logits / temperature

    if top_k is not None:
        top_k = min(
            top_k,
            logits.size(-1),
        )

        values, _ = torch.topk(
            logits,
            top_k,
            dim=-1,
        )

        minimum_value = values[:, [-1]]

        logits = torch.where(
            logits < minimum_value,
            torch.full_like(
                logits,
                float("-inf"),
            ),
            logits,
        )

    probabilities = F.softmax(
        logits,
        dim=-1,
    )

    return torch.multinomial(
        probabilities,
        num_samples=1,
    )