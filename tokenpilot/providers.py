"""LLM providers: a real Anthropic-backed provider and a deterministic mock.

Both implement the same tiny protocol: complete(model, prompt) -> Completion.
This is what lets optimizer/evaluator/gate stay provider-agnostic.
"""

import math
import threading
from dataclasses import dataclass
from typing import Protocol

# Two-tier price table (USD per 1M tokens). Two tiers is enough to prove
# auto-routing savings; adding more providers/tiers is a config change.
# Source: Anthropic's pricing page,
# https://platform.claude.com/docs/en/about-claude/pricing
# Update PRICES_AS_OF whenever these prices are changed or re-checked.
PRICES_AS_OF = "2026-12-31"
PRICE_TABLE = {
    "claude-opus-5": {"tier": "expensive", "input_per_mtok": 5.00, "output_per_mtok": 25.00},
    "claude-sonnet-5": {"tier": "mid", "input_per_mtok": 2.00, "output_per_mtok": 10.00},
    "claude-haiku-4-5-20251001": {"tier": "cheap", "input_per_mtok": 1.00, "output_per_mtok": 5.00},
}

CHEAP_MODEL = "claude-haiku-4-5-20251001"


def model_tier(model: str) -> str:
    return PRICE_TABLE.get(model, {}).get("tier", "unknown")


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    prices = PRICE_TABLE[model]
    return (
        (input_tokens / 1_000_000) * prices["input_per_mtok"]
        + (output_tokens / 1_000_000) * prices["output_per_mtok"]
    )


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    # True when the model stopped because it hit max_tokens (output cut off).
    truncated: bool = False


class ProviderError(Exception):
    """Raised when an LLM provider call fails (auth, rate limit, network, bad model)."""


class Provider(Protocol):
    def complete(self, model: str, prompt: str) -> Completion: ...


class MockProvider:
    """Deterministic, zero-network provider used for local demos and tests.

    Matches the eval case whose raw `input` text appears in the prompt, then
    returns its canned mock_baseline/mock_candidate response depending on
    whether `model` is the expensive/mid tier (baseline) or the cheap tier
    (candidate). Token counts are fabricated from word counts so cost math
    still exercises the real pricing logic.
    """

    def __init__(self, eval_cases):
        self._cases = list(eval_cases)

    def complete(self, model: str, prompt: str) -> Completion:
        matched = None
        for case in self._cases:
            if case.input in prompt:
                matched = case
                break

        if matched is None:
            text = ""
        elif model_tier(model) == "cheap":
            text = matched.mock_candidate or ""
        else:
            text = matched.mock_baseline or ""

        input_tokens = max(1, len(prompt.split()))
        output_tokens = max(1, len(text.split()))
        return Completion(text=text, input_tokens=input_tokens, output_tokens=output_tokens)


class AnthropicProvider:
    """Thin wrapper around the real Anthropic SDK. Only imported/used when a
    real API key is supplied; never touched by --mock runs."""

    def __init__(self, api_key=None):
        import anthropic  # imported lazily so --mock never requires the package

        self._api_error = anthropic.APIError
        self.client = anthropic.Anthropic(api_key=api_key)

    def complete(self, model: str, prompt: str) -> Completion:
        try:
            response = self.client.messages.create(
                model=model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
        except self._api_error as e:
            raise ProviderError(f"{model}: {type(e).__name__}: {e}") from e
        text = "".join(block.text for block in response.content if hasattr(block, "text"))
        return Completion(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            truncated=getattr(response, "stop_reason", None) == "max_tokens",
        )


class BudgetExceeded(ProviderError):
    """Raised by MeteredProvider once cumulative spend passes max_spend."""


class MeteredProvider:
    """Wraps any provider and totals the USD cost of every call made through it,
    including llm_judge calls. If max_spend is set, raises BudgetExceeded after
    the call that pushes spent_usd over the cap (so a run can overshoot by one
    call)."""

    def __init__(self, inner, max_spend=None):
        self.inner = inner
        self.max_spend = max_spend
        # Per-call costs, summed with fsum so the total is exact and independent
        # of call order (calls may come from worker threads with --concurrency).
        self._costs = []
        self._lock = threading.Lock()

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return math.fsum(self._costs)

    def complete(self, model: str, prompt: str) -> Completion:
        completion = self.inner.complete(model, prompt)
        cost = compute_cost(model, completion.input_tokens, completion.output_tokens)
        with self._lock:
            self._costs.append(cost)
            spent = math.fsum(self._costs)
        if self.max_spend is not None and spent > self.max_spend:
            raise BudgetExceeded(
                f"spent ${spent:.6f}, over the --max-spend cap of ${self.max_spend:.6f}"
            )
        return completion
