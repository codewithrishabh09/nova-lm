import torch
from torch import nn


class BigramLanguageModel(nn.Module):
    """A minimal character-level bigram language model."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()

        self.token_embedding_table = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=vocab_size,
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            idx:
                Input token IDs with shape (batch_size, sequence_length).

            targets:
                Expected next-token IDs with the same shape as idx.

        Returns:
            logits:
                Shape (batch_size, sequence_length, vocab_size).

            loss:
                Cross-entropy loss if targets are provided.
        """

        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:
            batch_size, sequence_length, vocab_size = logits.shape

            logits = logits.view(
                batch_size * sequence_length,
                vocab_size,
            )

            targets = targets.view(
                batch_size * sequence_length
            )

            loss = nn.functional.cross_entropy(
                logits,
                targets,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
    ) -> torch.Tensor:
        """Generate new tokens from an initial sequence."""

        for _ in range(max_new_tokens):
            logits, _ = self(idx)

            # We only care about the last token.
            logits = logits[:, -1, :]

            # Convert logits into probabilities.
            probabilities = torch.softmax(logits, dim=-1)

            # Sample the next token.
            next_token = torch.multinomial(
                probabilities,
                num_samples=1,
            )

            # Append the new token.
            idx = torch.cat(
                (idx, next_token),
                dim=1,
            )

        return idx