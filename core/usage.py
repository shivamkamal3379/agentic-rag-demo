"""Token usage and cost accounting via a LangChain callback.

Attach a fresh `UsageTracker` to each request's run config; it sums the `usage_metadata`
of every chat-model call made anywhere inside the graph (router, grader, generator, ...).
Prices are USD per 1M tokens and are a static table: update them when providers change prices.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

# (input, output) USD per 1M tokens, list prices as of Dec 2026 - update when providers change
# them. Used only when a provider does not report the cost itself. Local models (Ollama) cost 0.
PRICES_PER_M: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
}


def price_for(model: str) -> tuple[float, float]:
    for name, price in PRICES_PER_M.items():
        if model.startswith(name):
            return price
    return (0.0, 0.0)


@dataclass
class UsageTracker(BaseCallbackHandler):
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    reported_cost_usd: float = 0.0  # when the provider/client reports cost per call
    cost_reported_calls: int = 0
    client_overhead_ms: float = 0.0  # time spent in the local client, not the model API
    models: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for gens in response.generations:
            for gen in gens:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) if msg is not None else None
                if not usage:
                    continue
                meta = getattr(msg, "response_metadata", {}) or {}
                model = meta.get("model_name") or meta.get("model", "")
                with self._lock:
                    if meta.get("cost_usd") is not None:
                        self.reported_cost_usd += float(meta["cost_usd"])
                        self.cost_reported_calls += 1
                    self.client_overhead_ms += float(meta.get("client_overhead_ms", 0.0))
                    self.input_tokens += int(usage.get("input_tokens", 0))
                    self.output_tokens += int(usage.get("output_tokens", 0))
                    self.calls += 1
                    if model:
                        self.models.add(str(model))

    def cost_usd(self, model: str) -> float:
        if self.calls and self.cost_reported_calls == self.calls:
            return self.reported_cost_usd
        pin, pout = price_for(model)
        return (self.input_tokens * pin + self.output_tokens * pout) / 1_000_000

    def summary(self, model: str) -> dict[str, Any]:
        return {
            "llm_calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd(model), 6),
            "client_overhead_ms": round(self.client_overhead_ms, 1),
        }
