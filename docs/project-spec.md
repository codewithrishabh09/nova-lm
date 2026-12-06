# NOVA-LM Project Specification

## 1. Project Objective

Build a small decoder-only Transformer language model from scratch.

The model must be capable of:

1. Accepting tokenized text.
2. Predicting the next token.
3. Being trained using causal language modeling.
4. Generating text from a prompt.
5. Being evaluated using validation loss and perplexity.
6. Being served through an inference API in a later phase.

---

## 2. Engineering Principles

- Understand before implementing.
- Prefer simple implementations first.
- Avoid pretrained model weights.
- Avoid external LLM APIs.
- Keep experiments reproducible.
- Write tests for important components.
- Measure performance instead of guessing.
- Keep architecture modular.

---

## 3. Initial Model

The first production-like model configuration will be selected
after the hardware audit.

Initial target:

- Decoder-only Transformer
- Small parameter count
- Short context window
- Causal self-attention
- Cross-entropy language modeling objective

---

## 4. Training Objective

Given a sequence:

X = [x1, x2, ..., xn]

the model predicts:

[x2, x3, ..., xn+1]

The primary training objective is next-token prediction.

---

## 5. Initial Evaluation

We will track:

- Training loss
- Validation loss
- Perplexity
- Training throughput
- Tokens per second
- Memory usage

---

## 6. Future Engineering Work

- BPE tokenizer
- Transformer blocks
- RoPE
- RMSNorm
- KV cache
- Sampling strategies
- Quantization
- Batch inference
- FastAPI inference server
- Load testing