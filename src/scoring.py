"""The contest's score: how much a prediction adds to the earnings surprise.

Within a quarter, the organizers turn each event's abnormal return (``car1``)
and its earnings surprise into percentile ranks (Koijen and Levy 2026, equation
8). A contestant's prediction is not ranked: it enters as submitted. The score
is the gain in R2 from adding the prediction to a regression of the return's
rank on the surprise's rank (the paper's equation 3):

    delta R2 = R2(y ~ prediction + surprise) - R2(y ~ surprise)

So the score ignores a shift or a rescaling of the predictions and nothing else:
replacing predictions by their own ranks changes it. The return is ranked over
every event of the quarter that has one; the surprise over the events whose
surprise is available; the regressions run on the events with both.

``percentile_ranks`` makes the ranks and ``delta_r2`` the score, both in plain
Python exactly as the organizers compute them. ``fast_delta_r2`` is the same
number with numpy, for bootstraps.

A port of the organizers' ``examples/src/examples/scoring.py`` (MIT,
Copyright (c) 2026 Explaining Markets, github.com/explaining-markets/examples).

"""

import numpy as np

DEGENERATE_SD = 1e-6


def percentile_ranks(values):
    """Percentile ranks in [0, 1] (min 0, max 1, ties share the average rank)."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = ((i + j) / 2.0) / (n - 1)
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def r2_one(xs, ys):
    """R2 of y on one regressor (the surprise-only benchmark)."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= n * DEGENERATE_SD**2:
        return None
    beta = sxy / sxx
    alpha = my - beta * mx
    ss_res = sum((y - (alpha + beta * x)) ** 2 for x, y in zip(xs, ys))
    return 0.0 if syy == 0.0 else 1.0 - ss_res / syy


def r2_two(x1, x2, ys):
    """R2 of y on the prediction and the surprise percentile (closed form)."""
    n = len(ys)
    m1, m2, my = sum(x1) / n, sum(x2) / n, sum(ys) / n
    s11 = sum((a - m1) ** 2 for a in x1)
    s22 = sum((b - m2) ** 2 for b in x2)
    s12 = sum((a - m1) * (b - m2) for a, b in zip(x1, x2))
    s1y = sum((a - m1) * (y - my) for a, y in zip(x1, ys))
    s2y = sum((b - m2) * (y - my) for b, y in zip(x2, ys))
    syy = sum((y - my) ** 2 for y in ys)
    if s22 <= n * DEGENERATE_SD**2:
        return None
    if s11 <= n * DEGENERATE_SD**2:
        return r2_one(x2, ys)
    det = s11 * s22 - s12 * s12
    if det == 0.0:
        return None
    b1 = (s22 * s1y - s12 * s2y) / det
    b2 = (s11 * s2y - s12 * s1y) / det
    a = my - b1 * m1 - b2 * m2
    ss_res = sum((y - (a + b1 * p + b2 * q)) ** 2 for p, q, y in zip(x1, x2, ys))
    return 0.0 if syy == 0.0 else 1.0 - ss_res / syy


def delta_r2(pred, surprise_pct, y):
    """The contest score: R2(y ~ prediction + surprise) - R2(y ~ surprise)."""
    full = r2_two(list(pred), list(surprise_pct), list(y))
    base = r2_one(list(surprise_pct), list(y))
    if full is None or base is None:
        return np.nan
    return full - base


def fast_delta_r2(p, s, y):
    """numpy version of ``delta_r2`` for the bootstrap."""
    X2 = np.column_stack([np.ones_like(s), s])
    X3 = np.column_stack([X2, p])
    tss = ((y - y.mean()) ** 2).sum()
    r_2 = y - X2 @ np.linalg.lstsq(X2, y, rcond=None)[0]
    r_3 = y - X3 @ np.linalg.lstsq(X3, y, rcond=None)[0]
    return ((r_2**2).sum() - (r_3**2).sum()) / tss


def pct_rank(x):
    """Percentile ranks in [0, 1] with numpy, ties averaged (as ``percentile_ranks``).

    >>> pct_rank(np.array([3.0, 1.0, 2.0, 2.0])).tolist()
    [1.0, 0.0, 0.5, 0.5]
    """
    import pandas as pd

    x = pd.Series(x)
    n = x.notna().sum()
    if n <= 1:
        return np.full(len(x), 0.5)
    return ((x.rank(method="average") - 1) / (n - 1)).to_numpy()
