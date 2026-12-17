"""Agreement metrics between judge scores and reference labels. Pure Python, no numpy needed."""

from __future__ import annotations

from statistics import mean


def exact(pairs: list[tuple[int, int]]) -> float:
    return sum(a == b for a, b in pairs) / len(pairs)


def within_one(pairs: list[tuple[int, int]]) -> float:
    return sum(abs(a - b) <= 1 for a, b in pairs) / len(pairs)


def mae(pairs: list[tuple[int, int]]) -> float:
    return mean(abs(a - b) for a, b in pairs)


def bias(pairs: list[tuple[int, int]]) -> float:
    """Mean (judge - reference). Positive means the judge is too generous."""
    return mean(b - a for a, b in pairs)


def quadratic_kappa(pairs: list[tuple[int, int]], lo: int = 1, hi: int = 4) -> float:
    """Cohen's kappa with quadratic weights: the standard agreement metric for ordinal scores."""
    k = hi - lo + 1
    n = len(pairs)
    observed = [[0.0] * k for _ in range(k)]
    for a, b in pairs:
        observed[a - lo][b - lo] += 1
    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * observed[i][j]
            den += w * row[i] * col[j] / n
    return 1.0 - num / den if den else 1.0


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for m in range(i, j + 1):
            ranks[order[m]] = avg
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = _ranks(x), _ranks(y)
    mx, my = mean(rx), mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy) if vx and vy else 0.0


def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    idx = (len(s) - 1) * p
    lo, hi = int(idx), min(int(idx) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def summarize(pairs: list[tuple[int, int]]) -> dict:
    return {
        "n": len(pairs),
        "exact": round(exact(pairs), 3),
        "within_1": round(within_one(pairs), 3),
        "qwk": round(quadratic_kappa(pairs), 3),
        "mae": round(mae(pairs), 3),
        "bias": round(bias(pairs), 3),
    }
