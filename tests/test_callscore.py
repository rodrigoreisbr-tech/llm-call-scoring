"""Offline tests: no API key, no network. The LLM is replaced by a fake client."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from callscore.common import CRITERIA, DATA, LLM, load_rubric, read_jsonl
from callscore.evaluate import analyze, consistency, to_markdown
from callscore.generate import design_profiles, writer_prompt
from callscore.judge import evidence_found, score_call, system_prompt
from callscore.metrics import bias, exact, quadratic_kappa, spearman, summarize, within_one

TRANSCRIPT = """REP: Hi, this is Sam from LedgerLoop. Do you have a minute?
PROSPECT: Sure.
REP: How does your team handle supplier invoices today?
PROSPECT: We key them in by hand. It takes about 15 hours a week."""


class FakeClient:
    def __init__(self, payload: dict):
        self.payload = payload
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.payload)))],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200),
        )


# ---------- metrics ----------

def test_perfect_agreement():
    pairs = [(1, 1), (2, 2), (3, 3), (4, 4)]
    assert exact(pairs) == 1.0
    assert quadratic_kappa(pairs) == pytest.approx(1.0)
    assert bias(pairs) == 0


def test_qwk_penalizes_far_misses_more():
    near = [(1, 2), (2, 3), (3, 4), (4, 3), (1, 1), (2, 2), (3, 3), (4, 4)]
    far = [(1, 4), (2, 4), (3, 1), (4, 1), (1, 1), (2, 2), (3, 3), (4, 4)]
    assert quadratic_kappa(near) > quadratic_kappa(far)
    assert within_one(near) == 1.0


def test_bias_sign_means_generous_judge():
    assert bias([(2, 3), (3, 4)]) == 1.0
    assert bias([(3, 2)]) == -1.0


def test_spearman_handles_ties():
    assert spearman([1, 2, 2, 3], [10, 20, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_summarize_keys():
    s = summarize([(1, 1), (2, 3)])
    assert set(s) == {"n", "exact", "within_1", "qwk", "mae", "bias"}


# ---------- evidence check ----------

def test_evidence_ignores_case_punctuation_and_speaker():
    assert evidence_found("how does your team handle supplier invoices today", TRANSCRIPT)
    assert evidence_found("REP: How does your team handle supplier invoices today?", TRANSCRIPT)


def test_evidence_allows_ellipsis_and_line_breaks_in_order():
    assert evidence_found("Hi, this is Sam ... Do you have a minute?", TRANSCRIPT)
    assert evidence_found("We key them in by hand.\nIt takes about 15 hours", TRANSCRIPT)
    assert not evidence_found("It takes about 15 hours ... Hi, this is Sam", TRANSCRIPT)


def test_evidence_rejects_invented_quote():
    assert not evidence_found("We lose 20% of early-payment discounts", TRANSCRIPT)
    assert not evidence_found("", TRANSCRIPT)


def test_evidence_handles_curly_quotes():
    assert evidence_found("I" + chr(0x2019) + "ll send it", "REP: I'll send it today.")


# ---------- rubrics and prompts ----------

def test_rubrics_cover_all_criteria():
    for version in ("v1", "v2"):
        rubric = load_rubric(version)
        assert set(CRITERIA) <= set(rubric["criteria"])
    v2 = load_rubric("v2")
    assert v2["evidence_required"]
    for name in CRITERIA:
        assert set(v2["criteria"][name]) == {1, 2, 3, 4}


def test_v2_prompt_has_anchors_and_evidence_instruction():
    prompt = system_prompt(load_rubric("v2"))
    assert "verbatim quote" in prompt and "choose the lower one" in prompt
    assert "evidence" not in system_prompt(load_rubric("v1"))


# ---------- judge ----------

def test_score_call_parses_scores_and_checks_evidence():
    payload = {c: {"evidence": "How does your team handle supplier invoices today?", "score": 3} for c in CRITERIA}
    payload["value"] = {"evidence": "a quote that is not there", "score": 2}
    client = FakeClient(payload)
    out = score_call(LLM(client), "gpt-4.1", load_rubric("v2"), TRANSCRIPT)
    assert out["scores"]["opening"] == 3 and out["invalid"] == []
    assert out["evidence_found"]["opening"] is True and out["evidence_found"]["value"] is False
    assert out["cost_usd"] == pytest.approx((1000 * 2 + 200 * 8) / 1e6)
    assert client.calls[0]["temperature"] == 0.0


def test_score_call_flags_out_of_range_and_missing():
    payload = {c: {"score": 3} for c in CRITERIA}
    payload["opening"] = {"score": 7}
    del payload["next_step"]
    out = score_call(LLM(FakeClient(payload)), "gpt-4.1-mini", load_rubric("v1"), TRANSCRIPT)
    assert out["invalid"] == ["next_step", "opening"]
    assert out["evidence_found"]["discovery"] is None


# ---------- dataset ----------

def test_design_is_balanced_and_deterministic():
    a, b = design_profiles(), design_profiles()
    assert a == b and len(a) == 40
    for c in CRITERIA:
        for level in (1, 2, 3, 4):
            assert sum(p["labels"][c] == level for p in a) >= 2


def test_writer_prompt_fences_the_level():
    p = design_profiles()[0]
    prompt = writer_prompt(p, load_rubric("v2")["criteria"])
    assert "must NOT go beyond" in prompt


def test_dataset_labels_are_valid_and_audited():
    calls = read_jsonl(DATA / "calls.jsonl")
    assert len(calls) == 40
    for call in calls:
        assert set(call["labels"]) == set(CRITERIA)
        assert all(1 <= v <= 4 for v in call["labels"].values())
        for fix in call["audit"]:
            assert call["labels"][fix["criterion"]] == fix["corrected"] or fix["round"] == 1


# ---------- analysis ----------

def test_analyze_and_report():
    calls = [{"id": "a", "labels": dict.fromkeys(CRITERIA, 2)}, {"id": "b", "labels": dict.fromkeys(CRITERIA, 4)}]
    rows = [
        {"id": "a", "scores": dict.fromkeys(CRITERIA, 2), "evidence_found": dict.fromkeys(CRITERIA, True),
         "invalid": [], "cost_usd": 0.001, "latency_ms": 1000},
        {"id": "b", "scores": dict.fromkeys(CRITERIA, 3), "evidence_found": dict.fromkeys(CRITERIA, False),
         "invalid": [], "cost_usd": 0.003, "latency_ms": 3000},
    ]
    cfg = {"name": "v2 / test", "rubric": "v2", "model": "test"}
    result = analyze(cfg, rows, calls)
    assert result["overall"]["exact"] == 0.5
    assert result["overall"]["bias"] == -0.5
    assert result["evidence_verified"] == 0.5
    assert result["cost_per_call_usd"] == pytest.approx(0.002)
    assert consistency(rows, rows)["exact"] == 1.0
    assert "v2 / test" in to_markdown({"date": "x", "calls": 2, "configs": [result]})
