"""Run models over splits with an append-only JSONL cache keyed by text id.

Inference is the slow part, so every prediction is written as soon as it is
made and a rerun only computes what is missing. Routing experiments then read
these caches and never call a model.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import pandas as pd

from .config import CACHE_DIR, SEED
from .data import load_split, text_id
from .mlx_scorer import REVERSED_ORDER
from .privacy import inject_pii

MAX_CONSECUTIVE_FAILURES = 5


def slug(name: str) -> str:
    return name.replace("/", "__").replace(":", "_")


def cache_path(tag: str) -> Path:
    return CACHE_DIR / f"{slug(tag)}.jsonl"


def read_cache(tag: str) -> dict[str, dict]:
    path = cache_path(tag)
    if not path.exists():
        return {}
    out = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # half-written line from an interrupted run
            out[rec["id"]] = rec
    return out


def _repair_tail(path: Path) -> None:
    """Drop a trailing partial line so appends never glue onto it."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as f:
        f.seek(-1, 2)
        if f.read(1) == b"\n":
            return
    data = path.read_bytes()
    path.write_bytes(data[: data.rfind(b"\n") + 1])


def _run(tag: str, df: pd.DataFrame, fn, desc: str) -> dict[str, dict]:
    cache = read_cache(tag)
    todo = df[~df["id"].isin(cache)].drop_duplicates("id")
    path = cache_path(tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_tail(path)
    t0 = time.time()
    failed = in_a_row = 0
    with path.open("a") as f:
        for i, row in enumerate(todo.itertuples(index=False), 1):
            rec = {"id": row.id, **fn(row.text)}
            # A transient failure is not a prediction: caching it would score the model as wrong
            # forever. Leave the row out so a rerun retries it. A refusal is a real answer.
            if rec.get("error") not in (None, "refusal"):
                failed, in_a_row = failed + 1, in_a_row + 1
                if in_a_row >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(f"[{desc}] {in_a_row} failures in a row, last: {rec['error']}")
                continue
            in_a_row = 0
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cache[row.id] = rec
            if i % 50 == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                print(f"[{desc}] {i}/{len(todo)}  {rate:.2f}s/ex  eta {rate * (len(todo) - i) / 60:.1f} min", flush=True)
    if failed:
        print(f"[{desc}] {failed} requests failed and were not cached; run the command again to retry", flush=True)
    return cache


def local_tags(model: str) -> tuple[str, str]:
    return f"local:{model}", f"local-rev:{model}"


def run_local(model: str, df: pd.DataFrame, reverse_pass: bool = True):
    from .mlx_scorer import MLXScorer

    scorer = MLXScorer(model)
    tag, tag_rev = local_tags(model)
    _run(tag, df, lambda t: scorer.score(t).to_dict(), "local")
    if reverse_pass:
        _run(tag_rev, df, lambda t: scorer.score(t, REVERSED_ORDER).to_dict(), "local-rev")


def cloud_tag(spec: str) -> str:
    return f"cloud:{spec}"


def run_cloud(spec: str, df: pd.DataFrame):
    from .cloud import make_cloud

    cloud = make_cloud(spec)
    _run(cloud_tag(spec), df, lambda t: cloud.classify(t).to_dict(), "cloud")


# ---------------------------------------------------------------------------
PII_RATE = 0.2


def pii_variant(test: pd.DataFrame, rate: float = PII_RATE, seed: int = SEED) -> pd.DataFrame:
    """Copy of the test split where `rate` of the rows carry one synthetic PII phrase."""
    rng = random.Random(seed)
    rows = []
    for row in test.itertuples(index=False):
        text, kind = row.text, None
        if rng.random() < rate:
            text, kind = inject_pii(row.text, rng)
        rows.append({"id": text_id(text), "text": text, "label": row.label, "pii_injected": kind, "orig_id": row.id})
    return pd.DataFrame(rows)


def redacted_variant(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose text the policy would redact, in the redacted form the cloud would receive."""
    from .privacy import detect_pii, redact

    rows = []
    for row in df.itertuples(index=False):
        found = detect_pii(row.text)
        if found:
            red = redact(row.text, found)
            rows.append({"id": text_id(red), "text": red, "label": row.label})
    return pd.DataFrame(rows, columns=["id", "text", "label"])


def load_eval_split(name: str) -> pd.DataFrame:
    """Stored splits plus two derived ones: `test_pii` and `test_pii_redacted`."""
    if name == "test_pii":
        return pii_variant(load_split("test"))
    if name == "test_pii_redacted":
        return redacted_variant(pii_variant(load_split("test")))
    return load_split(name)
