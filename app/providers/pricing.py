"""Nominal per-unit rates used to *estimate* cost per call. On free tiers the
billed amount is $0, but we still attribute an estimated cost so the budget
guard and cost log are meaningful (Requirement: 'cost tracked per call')."""
from __future__ import annotations

# Gemini pricing (approx, USD). Free tier bills $0; these estimate what the
# same calls would cost on the paid tier so the number is real.
GEMINI_FLASH_INPUT_PER_MTOK = 0.075     # per 1M input tokens
GEMINI_FLASH_OUTPUT_PER_MTOK = 0.30     # per 1M output tokens
GEMINI_IMAGE_TOKENS = 258               # a single image ≈ 258 input tokens
GEMINI_EMBED_PER_MTOK = 0.0             # text-embedding-004 is free

# Local / fixture providers cost nothing.
ZERO = 0.0


def gemini_vision_cost(input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens / 1_000_000 * GEMINI_FLASH_INPUT_PER_MTOK
        + output_tokens / 1_000_000 * GEMINI_FLASH_OUTPUT_PER_MTOK
    )


def gemini_embed_cost(input_tokens: int) -> float:
    return input_tokens / 1_000_000 * GEMINI_EMBED_PER_MTOK
