import math


def perplexity_from_loss(loss: float) -> float:
    """Convert cross-entropy loss into perplexity."""

    if not math.isfinite(loss):
        raise ValueError(
            "loss must be finite"
        )

    if loss < 0:
        raise ValueError(
            "loss must be >= 0"
        )

    try:
        perplexity = math.exp(loss)
    except OverflowError as exc:
        raise ValueError(
            "loss is too large to compute perplexity"
        ) from exc

    if not math.isfinite(perplexity):
        raise ValueError(
            "perplexity must be finite"
        )

    return perplexity