from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from cascade.api import create_app
from cascade.cloud import AnthropicCloud, CloudResult
from cascade.mlx_scorer import ScoreResult
from cascade.privacy import PrivacyPolicy
from cascade.router import CascadeRouter


class FakeScorer:
    def __init__(self, probs):
        self.probs = probs

    def score(self, text, order=None):
        return ScoreResult(list(self.probs), 0.99, 100, False, 1.0)


class FixedError:
    def __init__(self, p):
        self.p = p

    def predict_error(self, f):
        return np.array([self.p])


class SpyCloud:
    def __init__(self):
        self.sent = []

    def classify(self, text):
        self.sent.append(text)
        return CloudResult(5, 100, 1, 2.0)   # "spor"


CONFIDENT = [0.9, 0.05, 0.01, 0.01, 0.01, 0.01, 0.01]
PII_TEXT = "okur tc kimlik no 10000000146 ile başvurdu"


def make(p_err, **kw):
    cloud = SpyCloud()
    return CascadeRouter(FakeScorer(CONFIDENT), FixedError(p_err), threshold=0.3, cloud=cloud, **kw), cloud


def test_confident_answer_stays_local():
    r, cloud = make(0.1)
    d = r.classify("meclis yeni yasayı kabul etti")
    assert d.route == "local" and d.label == "siyaset" and cloud.sent == []


def test_uncertain_clean_text_goes_to_cloud():
    r, cloud = make(0.8)
    d = r.classify("maç sonucu")
    assert d.route == "cloud" and d.label == "spor" and cloud.sent == ["maç sonucu"]


def test_policy_blocks_cloud_whatever_the_confidence():
    r, cloud = make(0.99)
    d = r.classify(PII_TEXT)
    assert d.route == "abstain" and d.label is None and cloud.sent == []
    r2, cloud2 = make(0.99, on_deny="local")
    assert r2.classify(PII_TEXT).route == "local_fallback" and cloud2.sent == []


def test_redact_mode_sends_only_redacted_text():
    r, cloud = make(0.99, policy=PrivacyPolicy(on_pii="redact"))
    d = r.classify(PII_TEXT)
    assert d.route == "cloud" and "10000000146" not in cloud.sent[0] and "[TCKN]" in cloud.sent[0]


def test_cloud_failure_falls_back_to_local():
    r, cloud = make(0.99)
    cloud.classify = lambda t: CloudResult(None, 0, 0, 1.0, error="APIConnectionError")
    d = r.classify("haber")
    assert d.route == "local_fallback" and d.label == "siyaset"


def test_api_endpoint():
    r, _ = make(0.1)
    client = TestClient(create_app(r))
    assert client.get("/health").json()["router_loaded"] is True
    body = client.post("/classify", json={"text": "meclis toplandı"}).json()
    assert body["route"] == "local" and body["label"] == "siyaset"
    assert client.post("/classify", json={"text": ""}).status_code == 422


class FakeMessages:
    def __init__(self, text, stop="end_turn"):
        self.text, self.stop, self.kwargs = text, stop, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            stop_reason=self.stop,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=300, output_tokens=4),
        )


def test_anthropic_cloud_parses_answer_without_network():
    msgs = FakeMessages("6")
    c = AnthropicCloud(model="claude-haiku-5-5", client=SimpleNamespace(messages=msgs))
    r = c.classify("galatasaray kazandı")
    assert r.pred == 5 and r.input_tokens == 300 and r.output_tokens == 4
    assert msgs.kwargs["model"] == "claude-haiku-5-5" and "temperature" not in msgs.kwargs


def test_anthropic_cloud_refusal_and_errors():
    c = AnthropicCloud(client=SimpleNamespace(messages=FakeMessages("", stop="refusal")))
    assert c.classify("x").pred is None and c.classify("x").error == "refusal"

    class Boom:
        def create(self, **kw):
            raise ConnectionError("down")

    assert AnthropicCloud(client=SimpleNamespace(messages=Boom())).classify("x").error == "ConnectionError"
