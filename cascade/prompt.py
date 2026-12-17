"""One prompt for every model, so local and cloud answer the same question."""
from __future__ import annotations

from .config import LABELS_TR, MAX_WORDS

INSTRUCTION = "Aşağıdaki Türkçe haber metninin kategorisini seç."
ANSWER_RULE = "Yalnızca kategori numarasını yaz."


def clean_text(text: str, max_words: int = MAX_WORDS) -> tuple[str, bool]:
    """TTC4900 joins multi-word named entities with '_' (koray_aydın); undo that and truncate."""
    words = text.replace("_", " ").split()
    return " ".join(words[:max_words]), len(words) > max_words


def build_user_message(text: str, order: list[int] | None = None, max_words: int = MAX_WORDS) -> str:
    """`order[k]` is the label id shown as option k+1 (default: canonical order)."""
    order = order if order is not None else list(range(len(LABELS_TR)))
    body, _ = clean_text(text, max_words)
    options = "\n".join(f"{k + 1}. {LABELS_TR[lab]}" for k, lab in enumerate(order))
    return f"{INSTRUCTION}\n\nMetin: {body}\n\nKategoriler:\n{options}\n\n{ANSWER_RULE}"


def parse_answer(answer: str, order: list[int] | None = None) -> int | None:
    """Map a free-text model answer ("3", "3. ekonomi", "ekonomi") to a label id."""
    order = order if order is not None else list(range(len(LABELS_TR)))
    s = answer.strip().lower()
    for ch in s:
        if ch.isdigit():
            k = int(ch) - 1
            return order[k] if 0 <= k < len(order) else None
        if not ch.isspace() and ch not in "*`\"'(":
            break
    hits = [lab for lab in order if LABELS_TR[lab] in s]
    return hits[0] if len(hits) == 1 else None
