"""The cloud tier. Two interchangeable backends:

* `MLXStandInCloud`  - a larger local model (default Qwen3.5-9B) that plays the cloud role
                       so every experiment runs offline, for free and reproducibly.
* `AnthropicCloud`   - a real API call through the official `anthropic` SDK.

Both return a `CloudResult`; the router never knows which one it talks to.
Prices are per 1M tokens and only used to turn token counts into a cost estimate.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from .prompt import build_user_message, parse_answer

# USD per 1M tokens (input, output). Anthropic list prices, checked 2026-12-30.
PRICES = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# The stand-in has no price. For cost estimates it is billed as if it were this API model.
STANDIN_PRICED_AS = "claude-haiku-5-5"


@dataclass
class CloudResult:
    pred: int | None        # label id, None if the answer could not be parsed / call failed
    input_tokens: int
    output_tokens: int
    latency_ms: float
    raw: str = ""
    error: str | None = None

    def to_dict(self):
        return asdict(self)


def cost_usd(input_tokens: int, output_tokens: int, priced_as: str) -> float:
    p_in, p_out = PRICES[priced_as]
    return (input_tokens * p_in + output_tokens * p_out) / 1e6


class MLXStandInCloud:
    """Larger local MLX model scored exactly like the local tier (argmax over options)."""

    def __init__(self, model_name: str):
        from .mlx_scorer import MLXScorer

        self.scorer = MLXScorer(model_name)
        self.name = f"standin:{model_name}"
        self.priced_as = STANDIN_PRICED_AS

    def classify(self, text: str) -> CloudResult:
        r = self.scorer.score(text)
        pred = max(range(len(r.probs)), key=lambda i: r.probs[i])
        return CloudResult(pred, r.n_tokens, 1, r.latency_ms, raw=str(pred + 1))


class AnthropicCloud:
    """Claude through the official SDK. Credentials: `ant auth login` or ANTHROPIC_API_KEY."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.name = f"anthropic:{model}"
        self.priced_as = model if model in PRICES else "claude-opus-5-5"

    def classify(self, text: str) -> CloudResult:
        t0 = time.perf_counter()
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                output_config={"effort": self.effort},
                messages=[{"role": "user", "content": build_user_message(text)}],
            )
        except Exception as exc:  # network / API error -> treated as "no cloud answer"
            return CloudResult(None, 0, 0, (time.perf_counter() - t0) * 1000, error=type(exc).__name__)
        latency = (time.perf_counter() - t0) * 1000
        if resp.stop_reason == "refusal":
            return CloudResult(None, resp.usage.input_tokens, resp.usage.output_tokens, latency, error="refusal")
        text_out = "".join(b.text for b in resp.content if b.type == "text")
        return CloudResult(
            parse_answer(text_out),
            resp.usage.input_tokens,
            resp.usage.output_tokens,
            latency,
            raw=text_out[:50],
        )


def make_cloud_priced_as(spec: str) -> str:
    """Price table entry used for a cloud spec without instantiating it."""
    kind, _, name = spec.partition(":")
    if kind == "anthropic":
        return name if name in PRICES else "claude-opus-5-5"
    return STANDIN_PRICED_AS


def make_cloud(spec: str):
    """`standin:<hf-model>` or `anthropic:<model-id>`."""
    kind, _, name = spec.partition(":")
    if kind == "standin":
        return MLXStandInCloud(name)
    if kind == "anthropic":
        return AnthropicCloud(name or "claude-opus-5-5")
    raise ValueError(f"unknown cloud spec {spec!r}")
