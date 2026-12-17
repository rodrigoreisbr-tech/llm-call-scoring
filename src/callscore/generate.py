"""Synthetic dataset: sales calls written to a known score profile.

Each call gets a target score (1 to 4) per criterion. A writer model receives the behavioral
anchor of each target level and writes a realistic cold call that shows exactly that behavior.
The targets become the reference labels. No real customer, company or call is used.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

from .common import CRITERIA, DATA, LLM, load_rubric, write_jsonl

PRODUCT = ("LedgerLoop, a fictional accounts-payable automation software: it reads supplier invoices, matches "
           "them to purchase orders and routes approvals. Typical customers: companies with 50 to 1,000 employees "
           "that process 500+ invoices a month.")

INDUSTRIES = ["food distribution", "construction", "logistics", "private clinics", "retail chain", "manufacturing",
              "property management", "automotive dealers", "education group", "hospitality group"]
ROLES = ["Finance Manager", "Controller", "AP Supervisor", "CFO", "Operations Director"]
OBJECTIONS = ["we already use our ERP for that", "no budget this year", "send me an email",
              "we tried a tool like this and it failed", "I'm not the right person", "too busy right now"]

WRITER_SYSTEM = """You write realistic transcripts of outbound sales calls (cold calls) for training evaluators.
Write in English. Use only fictional people and companies. Lines start with "REP:" or "PROSPECT:".
The call must last 16 to 40 lines. The prospect raises the given objection at some point.
Make the rep's behavior match EXACTLY the level described for each criterion: no better, no worse.
Do not mention scores, criteria or levels inside the transcript.
Return JSON: {"transcript": "..."}"""

TIERS = {
    "poor": [1, 1, 2],
    "mixed": [1, 2, 3, 4],
    "good": [2, 3, 3, 4],
    "excellent": [3, 4, 4],
}


def design_profiles(n: int = 40, seed: int = 7) -> list[dict]:
    """Balanced design: every criterion gets every level, with realistic correlation between criteria."""
    rng = random.Random(seed)
    tiers = (["poor", "mixed", "good", "excellent"] * (n // 4 + 1))[:n]
    profiles = []
    for i, tier in enumerate(tiers):
        scores = {c: rng.choice(TIERS[tier]) for c in CRITERIA}
        profiles.append({
            "id": f"call-{i + 1:03d}",
            "tier": tier,
            "industry": rng.choice(INDUSTRIES),
            "role": rng.choice(ROLES),
            "objection": rng.choice(OBJECTIONS),
            "labels": scores,
        })
    # guarantee coverage: every level appears at least twice per criterion
    for c in CRITERIA:
        for level in (1, 2, 3, 4):
            while sum(p["labels"][c] == level for p in profiles) < 2:
                rng.choice(profiles)["labels"][c] = level
    return profiles


def writer_prompt(profile: dict, anchors: dict) -> str:
    lines = [f"Product: {PRODUCT}",
             f"Prospect: {profile['role']} at a {profile['industry']} company.",
             f"Objection the prospect raises: \"{profile['objection']}\".",
             "Rep behavior required, per criterion:"]
    for c in CRITERIA:
        level = profile["labels"][c]
        lines.append(f"- {c} (level {level}): {anchors[c][level]}")
        if level < 4:
            lines.append(f"    The rep must NOT go beyond this. Avoid anything like: {anchors[c][level + 1]}")
    lines.append("Before answering, check each criterion against the transcript and rewrite lines that "
                 "show a better or worse behavior than required.")
    return "\n".join(lines)


def generate(n: int = 40, model: str = "gpt-4.1", workers: int = 8, llm: LLM | None = None) -> dict:
    llm = llm or LLM()
    anchors = load_rubric("v2")["criteria"]
    profiles = design_profiles(n)

    def write(p: dict) -> dict:
        call = llm.json(model, WRITER_SYSTEM, writer_prompt(p, anchors), temperature=0.8, seed=int(p["id"][-3:]))
        return {**p, "transcript": call.data.get("transcript", ""), "writer_model": model,
                "writer_cost_usd": round(call.cost_usd, 5)}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(write, profiles))
    write_jsonl(DATA / "calls.jsonl", rows)
    return {"calls": len(rows), "cost_usd": round(sum(r["writer_cost_usd"] for r in rows), 4),
            "empty": sum(not r["transcript"] for r in rows)}
