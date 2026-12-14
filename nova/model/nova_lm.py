import torch
import torch.nn as nn
import torch.nn.functional as F

from nova.config import NOVAConfig
from nova.model.transformer_block import TransformerBlock


class NOVALM(nn.Module):
    """
    Tiny decoder-only Transformer language model.
    """

    def __init__(self, config: NOVAConfig) -> None:
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim,
        )

        self.position_embedding = nn.Embedding(
            config.block_size,
            config.embedding_dim,
        )

        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embedding_dim=config.embedding_dim,
                    num_heads=config.num_heads,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(config.embedding_dim)

        self.lm_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape (batch, sequence)"
            )

        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.config.block_size:
            raise ValueError(
                f"sequence length {sequence_length} exceeds "
                f"block_size {self.config.block_size}"
            )

        if input_ids.dtype != torch.long:
            raise ValueError("input_ids must use torch.long")

        positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        )

        token_embeddings = self.token_embedding(input_ids)

        position_embeddings = self.position_embedding(
            positions
        )

        x = token_embeddings + position_embeddings
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError(
                    "targets must have the same shape as input_ids"
                )

            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
    ) -> torch.Tensor:

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape (batch, sequence)"
            )

        if max_new_tokens < 0:
            raise ValueError(
                "max_new_tokens must be non-negative"
            )

        if temperature <= 0:
            raise ValueError(
                "temperature must be positive"
            )

        was_training = self.training
        self.eval()

        generated = input_ids

        for _ in range(max_new_tokens):
            context = generated[:, -self.config.block_size:]

            logits, _ = self(context)

            next_token_logits = logits[:, -1, :]

            next_token_logits = (
                next_token_logits / temperature
            )

            probabilities = F.softmax(
                next_token_logits,
                dim=-1,
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1,
            )

            generated = torch.cat(
                (generated, next_token),
                dim=1,
            )

        if was_training:
            self.train()

        return generated