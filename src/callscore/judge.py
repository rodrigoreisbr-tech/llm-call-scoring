"""The judge: scores one transcript against one rubric version and checks the evidence it quotes."""

from __future__ import annotations

import json
import re
import unicodedata

from .common import CRITERIA, LLM

_QUOTES = str.maketrans({chr(0x2018): "'", chr(0x2019): "'", chr(0x201C): '"', chr(0x201D): '"', chr(0x2014): "-", chr(0x2013): "-"})


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).lower()
    text = re.sub(r"^\s*(rep|prospect)\s*:\s*", " ", text, flags=re.MULTILINE)
    text = re.sub(r"[^a-z0-9$%' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def evidence_found(quote: str, transcript: str) -> bool:
    """True when the quote (ignoring case, punctuation and speaker tags) appears in the transcript.

    Quotes may skip text with "..." or a line break: every fragment must then appear, in order.
    """
    if not quote or not quote.strip():
        return False
    haystack = _norm(transcript)
    pos = 0
    fragments = [_norm(f) for f in re.split("[.]{3}|\n|" + chr(0x2026), quote)]
    fragments = [f for f in fragments if f]
    if not fragments:
        return False
    for frag in fragments:
        idx = haystack.find(frag, pos)
        if idx < 0:
            return False
        pos = idx + len(frag)
    return True


def system_prompt(rubric: dict) -> str:
    lo, hi = rubric["scale"]
    parts = [
        "You are a sales coach scoring the REP in an outbound sales call transcript.",
        f"Score each criterion with an integer from {lo} to {hi}.",
    ]
    for rule in rubric.get("rules", []):
        parts.append(f"- {rule}")
    parts.append("\nCriteria:")
    for name in CRITERIA:
        spec = rubric["criteria"][name]
        if isinstance(spec, dict):
            parts.append(f"\n{name}:")
            for level in sorted(spec, key=int):
                parts.append(f"  {level}: {spec[level]}")
        else:
            parts.append(f"\n{name}: {spec}")
    if rubric.get("evidence_required"):
        shape = '{"<criterion>": {"evidence": "<verbatim quote>", "score": <int>}, ...}'
        parts.append("\nFor each criterion, first copy the shortest verbatim quote that decides the score, "
                     "then give the score.")
    else:
        shape = '{"<criterion>": {"score": <int>}, ...}'
    parts.append(f"\nReturn JSON with exactly these keys: {', '.join(CRITERIA)}. Shape: {shape}")
    return "\n".join(parts)


def _coerce(value, lo: int, hi: int) -> int | None:
    try:
        score = int(value)
    except (TypeError, ValueError):
        return None
    return score if lo <= score <= hi else None


def score_call(llm: LLM, model: str, rubric: dict, transcript: str) -> dict:
    lo, hi = rubric["scale"]
    call = llm.json(model, system_prompt(rubric), f"Transcript:\n\n{transcript}", temperature=0.0, seed=1)
    scores, evidence, checks = {}, {}, {}
    for name in CRITERIA:
        item = call.data.get(name)
        if not isinstance(item, dict):
            item = {"score": item}
        scores[name] = _coerce(item.get("score"), lo, hi)
        quote = str(item.get("evidence") or "")
        evidence[name] = quote
        checks[name] = evidence_found(quote, transcript) if rubric.get("evidence_required") else None
    return {
        "scores": scores,
        "evidence": evidence,
        "evidence_found": checks,
        "invalid": sorted(n for n, s in scores.items() if s is None),
        "tokens_in": call.tokens_in,
        "tokens_out": call.tokens_out,
        "cost_usd": call.cost_usd,
        "latency_ms": call.latency_ms,
        "raw": json.dumps(call.data, ensure_ascii=False)[:4000],
    }
