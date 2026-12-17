"""Online cascade router: privacy policy -> local model -> error estimate -> accept / cloud / abstain."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .config import LABELS
from .estimators import features
from .mlx_scorer import REVERSED_ORDER
from .privacy import CloudPermission, PrivacyPolicy


@dataclass
class RouteDecision:
    label: str | None
    route: str                 # "local" | "cloud" | "abstain" | "local_fallback"
    p_error: float
    threshold: float
    permission: str
    pii_kinds: list[str]
    local_label: str
    local_confidence: float
    cloud_label: str | None
    reason: str
    latency_ms: float


class CascadeRouter:
    """`on_deny`: what to do when the answer is uncertain but the policy forbids the cloud.

    "abstain" hands the request to a human; "local" returns the local answer flagged as uncertain.
    """

    def __init__(self, scorer, estimator, threshold: float, cloud=None,
                 policy: PrivacyPolicy | None = None, uses_reverse_pass: bool = False,
                 on_deny: str = "abstain"):
        self.scorer = scorer
        self.estimator = estimator
        self.threshold = threshold
        self.cloud = cloud
        self.policy = policy or PrivacyPolicy()
        self.uses_reverse_pass = uses_reverse_pass
        self.on_deny = on_deny

    def p_error(self, text: str):
        r = self.scorer.score(text)
        p = np.array([r.probs])
        p_rev = np.array([self.scorer.score(text, REVERSED_ORDER).probs]) if self.uses_reverse_pass else None
        f = features(p, p_rev, np.array([r.option_mass]), np.array([r.n_tokens]))
        return r, float(self.estimator.predict_error(f)[0])

    def classify(self, text: str) -> RouteDecision:
        t0 = time.perf_counter()
        # The policy is decided first and on the text alone: confidence can never override it.
        decision = self.policy.decide(text)
        local, p_err = self.p_error(text)
        local_id = int(np.argmax(local.probs))

        def done(label, route, reason, cloud_label=None):
            return RouteDecision(
                label=label, route=route, p_error=p_err, threshold=self.threshold,
                permission=decision.permission.value, pii_kinds=decision.pii_kinds,
                local_label=LABELS[local_id], local_confidence=float(max(local.probs)),
                cloud_label=cloud_label, reason=reason,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        if p_err <= self.threshold:
            return done(LABELS[local_id], "local", "estimated error below threshold")
        if decision.permission == CloudPermission.DENY or self.cloud is None:
            why = "policy forbids cloud" if decision.permission == CloudPermission.DENY else "no cloud configured"
            if self.on_deny == "local":
                return done(LABELS[local_id], "local_fallback", f"uncertain; {why}; returning local answer")
            return done(None, "abstain", f"uncertain; {why}; needs human review")
        res = self.cloud.classify(decision.cloud_text)
        if res.pred is None:
            return done(LABELS[local_id], "local_fallback", f"cloud failed ({res.error}); returning local answer")
        sent = "redacted text" if decision.permission == CloudPermission.REDACTED else "text"
        return done(LABELS[res.pred], "cloud", f"uncertain; {sent} sent to cloud", LABELS[res.pred])
