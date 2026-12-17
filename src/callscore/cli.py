"""Command line: callscore generate | eval | score FILE."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(prog="callscore", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write the synthetic call dataset (data/calls.jsonl)")
    g.add_argument("--n", type=int, default=40)
    sub.add_parser("eval", help="score every call with every config and write results/")
    sub.add_parser("report", help="recompute metrics from saved judge outputs (no API calls)")
    s = sub.add_parser("score", help="score one transcript file")
    s.add_argument("file", type=Path)
    s.add_argument("--rubric", default="v2")
    s.add_argument("--model", default="gpt-4.1")
    args = parser.parse_args(argv)

    if args.cmd == "generate":
        from .generate import generate

        print(json.dumps(generate(args.n), indent=2))
    elif args.cmd == "eval":
        from .evaluate import run_all

        report = run_all()
        from .evaluate import to_markdown

        print(to_markdown(report))
    elif args.cmd == "report":
        from .evaluate import rebuild, to_markdown

        print(to_markdown(rebuild()))
    elif args.cmd == "score":
        from .common import LLM, load_rubric
        from .judge import score_call

        out = score_call(LLM(), args.model, load_rubric(args.rubric), args.file.read_text(encoding="utf-8"))
        out.pop("raw", None)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
