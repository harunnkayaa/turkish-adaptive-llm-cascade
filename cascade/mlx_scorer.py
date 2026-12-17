"""Score the label options of a prompt with one forward pass of an MLX model.

Instead of sampling text we read the next-token distribution at the answer
position and keep only the option tokens "1".."7". This gives a full
probability vector per request, which is what the confidence estimators need.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

from .config import N_LABELS
from .prompt import build_user_message, clean_text

# Second-pass option order used for the order-consistency signal.
REVERSED_ORDER = list(reversed(range(N_LABELS)))


@dataclass
class ScoreResult:
    probs: list[float]          # P(label) in canonical label order, renormalised over options
    option_mass: float          # share of the full-vocabulary probability on the option tokens
    n_tokens: int               # prompt length in model tokens
    truncated: bool
    latency_ms: float

    def to_dict(self):
        return asdict(self)


class MLXScorer:
    def __init__(self, model_name: str):
        import mlx.core as mx  # imported lazily: tests run without MLX
        from mlx_lm import load

        self.mx = mx
        self.model_name = model_name
        self.model, self.tokenizer = load(model_name)
        self.option_ids = []
        for k in range(N_LABELS):
            ids = self.tokenizer.encode(str(k + 1), add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"option '{k + 1}' is not a single token for {model_name}: {ids}")
            self.option_ids.append(ids[0])

    # -- prompt -----------------------------------------------------------
    def render(self, text: str, order: list[int] | None = None) -> list[int]:
        msgs = [{"role": "user", "content": build_user_message(text, order)}]
        try:
            prompt = self.tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    # -- forward ----------------------------------------------------------
    def _last_logits(self, tokens: list[int]):
        """Next-token logits after `tokens`, computing the LM head for the last position only."""
        mx = self.mx
        x = mx.array(tokens)[None]
        lm = getattr(self.model, "language_model", self.model)
        backbone = getattr(lm, "model", None)
        if backbone is None:  # unknown layout: fall back to full logits
            return self.model(x)[0, -1]
        h = backbone(x)[:, -1:, :]
        if getattr(lm, "args", None) is not None and getattr(lm.args, "tie_word_embeddings", False):
            out = backbone.embed_tokens.as_linear(h)
        else:
            out = lm.lm_head(h)
        return out[0, -1]

    def score(self, text: str, order: list[int] | None = None) -> ScoreResult:
        order = order if order is not None else list(range(N_LABELS))
        t0 = time.perf_counter()
        tokens = self.render(text, order)
        return self._result(self._last_logits(tokens), order, len(tokens), text, t0)

    def _result(self, logits, order, n_tokens, text, t0) -> ScoreResult:
        mx = self.mx
        logits = logits.astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        opt = logp[mx.array(self.option_ids)]
        mx.eval(opt)
        opt_list = opt.tolist()
        mass = sum(math.exp(v) for v in opt_list)
        shown = [math.exp(v) / mass for v in opt_list]      # prob of option k (as displayed)
        probs = [0.0] * N_LABELS
        for k, lab in enumerate(order):
            probs[lab] = shown[k]
        return ScoreResult(
            probs=probs,
            option_mass=mass,
            n_tokens=n_tokens,
            truncated=clean_text(text)[1],
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
