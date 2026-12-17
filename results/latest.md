# Results (2026-12-17, 40 calls)

| Config | Exact | Within 1 | QWK | MAE | Bias | Total rank (Spearman) | Evidence verified | Cost / call | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 / gpt-4.1-mini | 51% | 90% | 0.70 | 0.59 | +0.54 | 0.92 | n/a | $0.00031 | 1.75s | 2.08s |
| v1 / gpt-4.1 | 69% | 96% | 0.83 | 0.35 | +0.31 | 0.98 | n/a | $0.00157 | 1.13s | 1.6s |
| v2 / gpt-4.1-mini | 68% | 97% | 0.84 | 0.35 | +0.21 | 0.95 | 98% | $0.00091 | 5.76s | 14.71s |
| v2 / gpt-4.1 | 75% | 98% | 0.88 | 0.27 | +0.01 | 0.96 | 98% | $0.00433 | 1.87s | 2.5s |

## Per criterion (QWK)

| Criterion | v1 / gpt-4.1-mini | v1 / gpt-4.1 | v2 / gpt-4.1-mini | v2 / gpt-4.1 |
|---|---|---|---|---|
| opening | 0.71 | 0.97 | 0.93 | 1.00 |
| discovery | 0.66 | 0.79 | 0.74 | 0.91 |
| qualification | 0.75 | 0.76 | 0.80 | 0.76 |
| value | 0.56 | 0.70 | 0.77 | 0.91 |
| objection_handling | 0.73 | 0.84 | 0.82 | 0.88 |
| next_step | 0.69 | 0.86 | 0.92 | 0.83 |

Test-retest (v2 / gpt-4.1-mini, same inputs, temperature 0): 94% identical scores over 240 criterion scores.

Misses by 2+ levels (v2 / gpt-4.1): 4
