"""Shared constants and paths."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_PARQUET = DATA_DIR / "raw" / "ttc4900" / "train-00000-of-00001.parquet"
SPLIT_DIR = DATA_DIR / "splits"
CACHE_DIR = ROOT / "runs" / "cache"
RESULTS_DIR = ROOT / "results"

# TTC4900 label ids -> canonical (ASCII, as in the dataset) and display (Turkish) names.
LABELS = ["siyaset", "dunya", "ekonomi", "kultur", "saglik", "spor", "teknoloji"]
LABELS_TR = ["siyaset", "dünya", "ekonomi", "kültür", "sağlık", "spor", "teknoloji"]
N_LABELS = len(LABELS)

DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3.5-2B-4bit"
DEFAULT_CLOUD_STANDIN = "mlx-community/Qwen3.5-9B-4bit"

# Split sizes (after de-duplication). Every split is stratified by label.
#   fit   -> trains the error estimator (Method E)
#   calib -> selects routing thresholds (all methods)
#   test  -> reported once; never used for any choice
SPLIT_SIZES = {"fit": 900, "calib": 500, "test": 1000}
SEED = 42

MAX_WORDS = 120  # article is truncated to its first N words (title + lead carry the topic)
