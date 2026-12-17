"""Command line: python -m cascade <command>."""
from __future__ import annotations

import argparse
import json

from .config import DEFAULT_CLOUD_STANDIN, DEFAULT_LOCAL_MODEL


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cascade")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="dedupe TTC4900 and write fit/calib/test splits")

    p = sub.add_parser("local", help="run the local model (both option orders) on splits")
    p.add_argument("--model", default=DEFAULT_LOCAL_MODEL)
    p.add_argument("--splits", default="fit,calib,test,test_pii")
    p.add_argument("--no-reverse", action="store_true")

    p = sub.add_parser("cloud", help="run the cloud tier on splits")
    p.add_argument("--cloud", default=f"standin:{DEFAULT_CLOUD_STANDIN}")
    p.add_argument("--splits", default="calib,test,test_pii,test_pii_redacted")

    p = sub.add_parser("evaluate", help="fit estimators, pick thresholds on calib, report on test")
    p.add_argument("--model", default=DEFAULT_LOCAL_MODEL)
    p.add_argument("--cloud", default=f"standin:{DEFAULT_CLOUD_STANDIN}")
    p.add_argument("--out", default=None)

    p = sub.add_parser("serve", help="start the FastAPI router")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        from .data import prepare

        print(json.dumps(prepare(), indent=2))
    elif a.cmd in ("local", "cloud"):
        import pandas as pd

        from .runner import load_eval_split, run_cloud, run_local

        df = pd.concat([load_eval_split(s) for s in a.splits.split(",")], ignore_index=True)
        if a.cmd == "local":
            run_local(a.model, df, reverse_pass=not a.no_reverse)
        else:
            run_cloud(a.cloud, df)
    elif a.cmd == "evaluate":
        from .evaluate import evaluate

        evaluate(a.model, a.cloud, a.out)
    elif a.cmd == "serve":
        import uvicorn

        uvicorn.run("cascade.api:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
