# llm-call-scoring

**Can an LLM score sales calls the way a sales coach would? This repo measures it.**

An LLM-as-a-judge harness for outbound sales calls: a versioned rubric, a judge that must quote the transcript to justify every score, a check that the quote really exists, and agreement metrics against reference labels. Every number below is reproducible from the files in this repo.

[![ci](https://github.com/rodrigoreisbr-tech/llm-call-scoring/actions/workflows/ci.yml/badge.svg)](https://github.com/rodrigoreisbr-tech/llm-call-scoring/actions/workflows/ci.yml)

## Results (40 calls, 240 criterion scores)

| Rubric / judge model | Exact | Within 1 level | Weighted kappa | Bias | Evidence verified | Cost per call |
|---|---|---|---|---|---|---|
| v1 (one-line criteria) / gpt-4.1-mini | 51% | 90% | 0.70 | +0.54 | n/a | $0.0003 |
| v1 / gpt-4.1 | 69% | 96% | 0.83 | +0.31 | n/a | $0.0016 |
| v2 (anchors + evidence) / gpt-4.1-mini | 68% | 97% | 0.84 | +0.21 | 98% | $0.0009 |
| **v2 / gpt-4.1** | **75%** | **98%** | **0.88** | **+0.01** | **98%** | **$0.0043** |

*Weighted kappa is quadratic-weighted Cohen's kappa (1.0 = perfect agreement; 0.81 and above is "almost perfect" on the common Landis and Koch scale). Bias is the mean of judge score minus reference: positive means the judge is too generous. Full table, per-criterion breakdown and latency in [`results/latest.md`](results/latest.md).*

What the numbers say:

1. **The rubric matters more than the model.** Moving from one-line criteria to behavioral anchors lifted the small model from 0.70 to 0.84 kappa, which is above the large model on the old rubric (0.83), at 58% of its cost.
2. **Vague rubrics make judges generous.** With v1 both models scored the rep higher than the reference (+0.54 and +0.31 levels on average). Anchors plus the "pick the lower level when in doubt" rule brought gpt-4.1 to +0.01.
3. **Asking for evidence is cheap insurance.** 98% of the quotes the judge gave were found in the transcript. The other 2% are flagged per score, so a reviewer knows which ones to read.
4. **The judge is stable.** Scoring the same 40 calls twice at temperature 0 gave identical scores 94% of the time.
5. **Qualification is the weak criterion** (kappa 0.76 to 0.80). It asks the judge to count how many of four facts were established, and judges miscount. The next rubric version should turn it into a four-item checklist and compute the level in code.

## How it works

```
rubrics/v2.yaml ──► judge prompt ──► LLM (JSON) ──► score + verbatim quote per criterion
                                                         │
data/calls.jsonl (transcript + reference labels) ───────►├─► evidence check (quote exists in transcript?)
                                                         └─► metrics: exact, within-1, QWK, MAE, bias, Spearman
```

* **Rubric as data.** Each version is a YAML file ([v1](rubrics/v1.yaml), [v2](rubrics/v2.yaml)). The prompt is built from the file, so changing the rubric never means editing code, and old versions stay runnable for comparison.
* **Evidence before score.** In v2 the JSON asks for the quote first and the score second, so the model commits to what it saw before deciding.
* **Evidence check.** A quote passes if it appears in the transcript ignoring case, punctuation and speaker tags. A quote may skip text with `...` or a line break, as long as every fragment appears in order. An invented quote fails.
* **Cost and latency on every call.** Tokens, USD and milliseconds are stored with each score.

## The dataset

Real sales calls contain personal data, so this repo uses **40 synthetic calls** for a fictional accounts-payable software ("LedgerLoop") and fictional companies.

1. **Design first.** Each call gets a target level (1 to 4) for each of the six criteria, balanced so every level appears in every criterion ([`generate.py`](src/callscore/generate.py)).
2. **Write to the target.** gpt-4.1 writes a cold call that shows exactly that behavior. The prompt includes the anchor of the target level and the anchor of the level above as a "do not go beyond this" fence. Generating all 40 calls cost $0.16.
3. **Review by hand.** Every transcript was read against the anchors. Writers drift, mostly upwards: **18 of 240 labels (7.5%)** did not match the transcript and were corrected, 11 of them on qualification.
4. **Error analysis.** The first judge run left 8 misses of two levels or more. In 5 of them the reference was wrong, not the judge (for example, "I'll reach out again later in the year" had been labeled as an agreed meeting). Those 5 labels were fixed.

Each fix stays in the data with the original target, the new value and the reason (`audit` field in [`data/calls.jsonl`](data/calls.jsonl)). The results before the round-2 fixes are kept in [`results/history/`](results/history/): kappa for v2 / gpt-4.1 went from 0.85 to 0.88.

**The 4 misses left** (v2 / gpt-4.1) are real judgment calls worth reading: two cases where the prospect agreed to "a follow-up" with no date (reference 3, judge 1), one closed question the judge read as an open one, and one call where the judge counted an offer to invite a colleague as qualification.

## Limitations

* **Same model family on both sides.** gpt-4.1 wrote the calls and also judges them, which can inflate agreement (self-preference). A next step is to judge with a model from another provider.
* **One reviewer.** Labels come from the design plus one person's review, so there is no second human rater to compare the judge against. Before using this in production, two people should label the same calls: their agreement is the ceiling the judge should be measured against.
* **40 calls is small.** Differences of 2 to 3 points between configs are within noise. The rubric effect (0.70 to 0.84) is not.
* **English cold calls only.** Discovery calls, demos and other languages need their own anchors.

## Run it

```bash
git clone https://github.com/rodrigoreisbr-tech/llm-call-scoring && cd llm-call-scoring
uv venv -p 3.11 && uv pip install -e ".[dev]"

.venv/bin/pytest -q                 # 17 offline tests, no API key needed
.venv/bin/callscore report          # recompute every metric from the saved judge outputs, no API key

export OPENAI_API_KEY=...           # only for the commands below
.venv/bin/callscore score examples/call-008.txt          # score one call with v2 / gpt-4.1
.venv/bin/callscore eval            # re-run all 4 configs + retest (about $0.32)
.venv/bin/callscore generate        # rebuild the dataset (overwrites data/calls.jsonl and its audit trail)
```

CI runs the linter, the tests, and recomputes `results/latest.*` from the saved judge outputs to prove the published numbers match the data.

## Project layout

```
rubrics/            v1.yaml, v2.yaml (the rubric is the product)
data/calls.jsonl    40 synthetic calls: transcript, reference labels, original targets, audit trail
src/callscore/
  judge.py          prompt from rubric, scoring, evidence check
  metrics.py        exact, within-1, quadratic weighted kappa, MAE, bias, Spearman (pure Python)
  evaluate.py       runs configs, retest, error analysis, report
  generate.py       synthetic dataset design and writer
results/            latest.md / latest.json, raw judge outputs per config, history
```

## Why this exists

Sales teams usually review a small sample of calls by hand. An LLM can review all of them, but only if you can show it scores the way the coach would. This repo is that measurement, done in the open with synthetic data. The same approach (versioned rubric, evidence, agreement against a labeled set, cost per item) applies to any "LLM grades a document" problem: support tickets, contract clauses, claims.

---

Built by [Rodrigo Reis](https://github.com/rodrigoreisbr-tech). MIT license. · More projects and case studies at [godatablue.com](https://www.godatablue.com/en/projects/)
