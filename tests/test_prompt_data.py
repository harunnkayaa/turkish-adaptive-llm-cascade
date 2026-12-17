import pandas as pd

from cascade.data import deduplicate, make_splits
from cascade.prompt import build_user_message, clean_text, parse_answer


def test_clean_text_undoes_underscores_and_truncates():
    body, truncated = clean_text("genel başkan koray_aydın " + "kelime " * 10, max_words=5)
    assert body == "genel başkan koray aydın kelime" and truncated


def test_option_order_is_rendered():
    msg = build_user_message("metin", order=[6, 5, 4, 3, 2, 1, 0])
    assert "1. teknoloji" in msg and "7. siyaset" in msg


def test_parse_answer():
    assert parse_answer("3") == 2
    assert parse_answer(" 6. spor") == 5
    assert parse_answer("**4**") == 3
    assert parse_answer("ekonomi") == 2
    assert parse_answer("1", order=[6, 5, 4, 3, 2, 1, 0]) == 6
    assert parse_answer("bilmiyorum") is None
    assert parse_answer("9") is None


def test_dedup_drops_conflicting_texts():
    df = pd.DataFrame({"text": ["a", "a", "b", "b", "c"], "label": [0, 0, 1, 2, 3]})
    clean, stats = deduplicate(df)
    assert sorted(clean["text"]) == ["a", "c"] and stats["conflicting_texts"] == 1


def test_splits_are_disjoint_and_stratified():
    df = pd.DataFrame({"text": [f"t{i}" for i in range(700)], "label": [i % 7 for i in range(700)]})
    sp = make_splits(df, sizes={"fit": 140, "calib": 70, "test": 140}, seed=0)
    ids = [set(p["id"]) for p in sp.values()]
    assert all(not (a & b) for i, a in enumerate(ids) for b in ids[i + 1:])
    assert {k: len(v) for k, v in sp.items()} == {"fit": 140, "calib": 70, "test": 140}
    assert sp["test"]["label"].value_counts().nunique() == 1


def test_cache_survives_interrupted_write(tmp_path, monkeypatch):
    import pandas as pd
    from cascade import runner

    monkeypatch.setattr(runner, "CACHE_DIR", tmp_path)
    path = runner.cache_path("t")
    path.write_text('{"id": "a", "v": 1}\n{"id": "b", "v"')  # power cut mid-line
    assert set(runner.read_cache("t")) == {"a"}

    df = pd.DataFrame({"id": ["a", "b"], "text": ["x", "y"]})
    out = runner._run("t", df, lambda text: {"v": 2}, "t")
    assert out["b"]["v"] == 2
    assert set(runner.read_cache("t")) == {"a", "b"}
