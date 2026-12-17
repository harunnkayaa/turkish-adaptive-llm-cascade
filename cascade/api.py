"""HTTP service around the cascade router.

Configuration (environment):
  CASCADE_ROUTER   path to the router artifact written by `evaluate` (default results/router.pkl)
  CASCADE_CLOUD    cloud spec, e.g. standin:mlx-community/Qwen3.5-9B-4bit or anthropic:claude-opus-5-5;
                   "none" disables the cloud tier
  CASCADE_ON_PII   deny (default) | redact
  CASCADE_ON_DENY  abstain (default) | local
"""
from __future__ import annotations

import os
import pickle
from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import DEFAULT_CLOUD_STANDIN, RESULTS_DIR
from .privacy import PrivacyPolicy
from .router import CascadeRouter


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


def build_router_from_env() -> CascadeRouter:
    from .cloud import make_cloud
    from .mlx_scorer import MLXScorer

    path = os.environ.get("CASCADE_ROUTER", str(RESULTS_DIR / "router.pkl"))
    with open(path, "rb") as f:
        art = pickle.load(f)
    spec = os.environ.get("CASCADE_CLOUD", f"standin:{DEFAULT_CLOUD_STANDIN}")
    return CascadeRouter(
        scorer=MLXScorer(art["model"]),
        estimator=art["estimator"],
        threshold=art["threshold"],
        cloud=None if spec == "none" else make_cloud(spec),
        policy=PrivacyPolicy(on_pii=os.environ.get("CASCADE_ON_PII", "deny")),
        uses_reverse_pass=art["uses_reverse_pass"],
        on_deny=os.environ.get("CASCADE_ON_DENY", "abstain"),
    )


def create_app(router: CascadeRouter | None = None) -> FastAPI:
    app = FastAPI(title="Turkish Adaptive LLM Cascade", version="0.1.0")
    state = {"router": router}

    def get_router() -> CascadeRouter:
        if state["router"] is None:
            state["router"] = build_router_from_env()
        return state["router"]

    @app.get("/health")
    def health():
        return {"status": "ok", "router_loaded": state["router"] is not None}

    @app.post("/classify")
    def classify(req: ClassifyRequest):
        try:
            return asdict(get_router().classify(req.text))
        except FileNotFoundError as exc:
            raise HTTPException(503, f"router artifact missing: {exc}") from exc

    return app


app = create_app()
