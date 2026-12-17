"""Load TTC4900, remove duplicates and build stratified, disjoint splits."""
from __future__ import annotations

import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import RAW_PARQUET, SEED, SPLIT_DIR, SPLIT_SIZES


def text_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def load_raw(path=RAW_PARQUET) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.rename(columns={"category": "label"})
    df["text"] = df["text"].astype(str).str.strip()
    return df[["text", "label"]]


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicate texts. Texts that appear with >1 label are dropped entirely."""
    n_labels = df.groupby("text")["label"].nunique()
    conflicting = set(n_labels[n_labels > 1].index)
    clean = df[~df["text"].isin(conflicting)].drop_duplicates("text").reset_index(drop=True)
    stats = {
        "raw": len(df),
        "conflicting_texts": len(conflicting),
        "after_dedup": len(clean),
    }
    return clean, stats


def make_splits(df: pd.DataFrame, sizes=SPLIT_SIZES, seed=SEED) -> dict[str, pd.DataFrame]:
    total = sum(sizes.values())
    if total > len(df):
        raise ValueError(f"need {total} rows, have {len(df)}")
    pool, _ = train_test_split(df, train_size=total, stratify=df["label"], random_state=seed)
    out = {}
    rest = pool
    names = list(sizes)
    for name in names[:-1]:
        part, rest = train_test_split(
            rest, train_size=sizes[name], stratify=rest["label"], random_state=seed
        )
        out[name] = part
    out[names[-1]] = rest
    for name, part in out.items():
        part = part.copy()
        part["id"] = part["text"].map(text_id)
        out[name] = part.reset_index(drop=True)[["id", "text", "label"]]
    return out


def prepare(out_dir=SPLIT_DIR) -> dict:
    df, stats = deduplicate(load_raw())
    splits = make_splits(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        stats[name] = len(part)
    return stats


def load_split(name: str, split_dir=SPLIT_DIR) -> pd.DataFrame:
    path = split_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m cascade prepare` first")
    return pd.read_parquet(path)
