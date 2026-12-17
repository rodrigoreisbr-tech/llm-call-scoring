"""Experiment runner: score every call with every (rubric, model) config and compare against the labels."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from .common import CRITERIA, DATA, LLM, RESULTS, load_rubric, read_jsonl, write_jsonl
from .judge import score_call
from .metrics import percentile, spearman, summarize

CONFIGS = [
    {"name": "v1 / gpt-4.1-mini", "rubric": "v1", "model": "gpt-4.1-mini"},
    {"name": "v1 / gpt-4.1", "rubric": "v1", "model": "gpt-4.1"},
    {"name": "v2 / gpt-4.1-mini", "rubric": "v2", "model": "gpt-4.1-mini"},
    {"name": "v2 / gpt-4.1", "rubric": "v2", "model": "gpt-4.1"},
]


def slug(name: str) -> str:
    return name.replace(" / ", "__").replace(".", "_")


def run_config(cfg: dict, calls: list[dict], llm: LLM, workers: int = 8, tag: str = "") -> list[dict]:
    rubric = load_rubric(cfg["rubric"])

    def one(call: dict) -> dict:
        out = score_call(llm, cfg["model"], rubric, call["transcript"])
        return {"id": call["id"], "config": cfg["name"], **out}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, calls))
    write_jsonl(RESULTS / "runs" / f"{slug(cfg['name'])}{tag}.jsonl", rows)
    return rows


def analyze(cfg: dict, rows: list[dict], calls: list[dict]) -> dict:
    labels = {c["id"]: c["labels"] for c in calls}
    per_criterion, all_pairs = {}, []
    totals_ref, totals_judge = [], []
    for name in CRITERIA:
        pairs = [(labels[r["id"]][name], r["scores"][name]) for r in rows if r["scores"][name] is not None]
        per_criterion[name] = summarize(pairs)
        all_pairs += pairs
    for r in rows:
        if not r["invalid"]:
            totals_ref.append(sum(labels[r["id"]].values()))
            totals_judge.append(sum(r["scores"].values()))
    checks = [v for r in rows for v in r["evidence_found"].values() if v is not None]
    latencies = [r["latency_ms"] for r in rows]
    return {
        "config": cfg["name"],
        "rubric": cfg["rubric"],
        "model": cfg["model"],
        "overall": summarize(all_pairs),
        "per_criterion": per_criterion,
        "total_score_spearman": round(spearman(totals_ref, totals_judge), 3),
        "evidence_verified": round(sum(checks) / len(checks), 3) if checks else None,
        "invalid_scores": sum(len(r["invalid"]) for r in rows),
        "cost_per_call_usd": round(sum(r["cost_usd"] for r in rows) / len(rows), 6),
        "latency_p50_s": round(percentile(latencies, 0.5) / 1000, 2),
        "latency_p95_s": round(percentile(latencies, 0.95) / 1000, 2),
    }


def consistency(first: list[dict], second: list[dict]) -> dict:
    """Test-retest: how often the same config gives the same score twice."""
    b = {r["id"]: r["scores"] for r in second}
    pairs = [(r["scores"][c], b[r["id"]][c]) for r in first for c in CRITERIA
             if r["scores"][c] is not None and b[r["id"]][c] is not None]
    return {"exact": round(sum(x == y for x, y in pairs) / len(pairs), 3), "n": len(pairs)}


def run_all(configs: list[dict] | None = None, llm: LLM | None = None, retest: str | None = "v2 / gpt-4.1-mini") -> dict:
    llm = llm or LLM()
    calls = read_jsonl(DATA / "calls.jsonl")
    configs = configs or CONFIGS
    report = {"date": date.today().isoformat(), "calls": len(calls), "configs": []}
    for cfg in configs:
        rows = run_config(cfg, calls, llm)
        report["configs"].append(analyze(cfg, rows, calls))
        if cfg["name"] == retest:
            again = run_config(cfg, calls, llm, tag="__retest")
            report["retest"] = {"config": cfg["name"], **consistency(rows, again)}
    disagreements(report, calls)
    (RESULTS / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / "latest.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def rebuild(configs: list[dict] | None = None) -> dict:
    """Recompute every metric from the saved judge outputs (no API calls). Used after a label fix."""
    calls = read_jsonl(DATA / "calls.jsonl")
    previous = RESULTS / "latest.json"
    run_date = json.loads(previous.read_text())["date"] if previous.exists() else date.today().isoformat()
    report = {"date": run_date, "calls": len(calls), "configs": []}
    for cfg in configs or CONFIGS:
        rows = read_jsonl(RESULTS / "runs" / f"{slug(cfg['name'])}.jsonl")
        report["configs"].append(analyze(cfg, rows, calls))
        retest = RESULTS / "runs" / f"{slug(cfg['name'])}__retest.jsonl"
        if retest.exists():
            report["retest"] = {"config": cfg["name"], **consistency(rows, read_jsonl(retest))}
    disagreements(report, calls)
    (RESULTS / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / "latest.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def disagreements(report: dict, calls: list[dict], config: str = "v2 / gpt-4.1") -> None:
    """Largest misses of the best config, saved for error analysis."""
    path = RESULTS / "runs" / f"{slug(config)}.jsonl"
    if not path.exists():
        return
    labels = {c["id"]: c["labels"] for c in calls}
    misses = []
    for r in read_jsonl(path):
        for c in CRITERIA:
            s = r["scores"][c]
            if s is not None and abs(s - labels[r["id"]][c]) >= 2:
                misses.append({"id": r["id"], "criterion": c, "reference": labels[r["id"]][c], "judge": s,
                               "evidence": r["evidence"][c]})
    report["misses_by_2_or_more"] = misses


def to_markdown(report: dict) -> str:
    lines = [f"# Results ({report['date']}, {report['calls']} calls)", "",
             ("| Config | Exact | Within 1 | QWK | MAE | Bias | Total rank (Spearman) | Evidence verified "
             "| Cost / call | p50 | p95 |"),
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in report["configs"]:
        o = c["overall"]
        ev = f"{c['evidence_verified']:.0%}" if c["evidence_verified"] is not None else "n/a"
        lines.append(f"| {c['config']} | {o['exact']:.0%} | {o['within_1']:.0%} | {o['qwk']:.2f} | {o['mae']:.2f} "
                     f"| {o['bias']:+.2f} | {c['total_score_spearman']:.2f} | {ev} | ${c['cost_per_call_usd']:.5f} "
                     f"| {c['latency_p50_s']}s | {c['latency_p95_s']}s |")
    lines += ["", "## Per criterion (QWK)", "", "| Criterion | " + " | ".join(c["config"] for c in report["configs"]) + " |",
              "|---|" + "---|" * len(report["configs"])]
    for name in CRITERIA:
        lines.append(f"| {name} | " + " | ".join(f"{c['per_criterion'][name]['qwk']:.2f}" for c in report["configs"]) + " |")
    if "retest" in report:
        r = report["retest"]
        lines += ["", (f"Test-retest ({r['config']}, same inputs, temperature 0): {r['exact']:.0%} identical scores "
                      f"over {r['n']} criterion scores.")]
    if report.get("misses_by_2_or_more") is not None:
        lines += ["", f"Misses by 2+ levels (v2 / gpt-4.1): {len(report['misses_by_2_or_more'])}"]
    return "\n".join(lines) + "\n"
