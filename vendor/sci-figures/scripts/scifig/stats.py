#!/usr/bin/env python3
"""The statistics the charts print or draw - kept in one place so the number in
the figure, the number in the report and the number in the caption are the same.

Everything returns plain dicts of floats; nothing here draws.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as st

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed it


def clean(v) -> np.ndarray:
    a = np.asarray(v, dtype=float).ravel()
    return a[np.isfinite(a)]


def describe(v) -> dict:
    a = clean(v)
    if a.size == 0:
        return {"n": 0}
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "median": float(med), "q1": float(q1), "q3": float(q3),
            "min": float(a.min()), "max": float(a.max())}


def mean_ci(v, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and its t-based confidence interval."""
    a = clean(v)
    if a.size == 0:
        return np.nan, np.nan, np.nan
    m = float(a.mean())
    if a.size < 2:
        return m, m, m
    half = float(st.t.ppf(0.5 + level / 2.0, a.size - 1) * a.std(ddof=1) / np.sqrt(a.size))
    return m, m - half, m + half


def spread(v, kind: str = "ci", level: float = 0.95) -> tuple[float, float, float]:
    """(centre, lo, hi) for an error bar: 'ci' (t-based), 'sem', 'sd' or 'iqr' (median, quartiles)."""
    a = clean(v)
    if a.size == 0:
        return np.nan, np.nan, np.nan
    if kind == "iqr":
        q1, med, q3 = np.percentile(a, [25, 50, 75])
        return float(med), float(q1), float(q3)
    m = float(a.mean())
    if kind == "ci":
        return mean_ci(a, level)
    sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
    half = sd / np.sqrt(a.size) if kind == "sem" else sd
    return m, m - half, m + half


SPREAD_LABEL = {"ci": "95% CI of the mean", "sem": "SEM", "sd": "SD", "iqr": "interquartile range"}


def kde(v, grid=None, n: int = 256, cut: float = 0.0, bw=None):
    """Gaussian KDE on a grid.  `cut` extends the grid by that many bandwidths
    beyond the data (0 = stop at the data range, so a density never invents
    values that were not observed)."""
    a = clean(v)
    if a.size < 2 or np.ptp(a) == 0:
        g = np.array([a[0] if a.size else 0.0]) if grid is None else np.asarray(grid, float)
        return g, np.zeros_like(g)
    k = st.gaussian_kde(a, bw_method=bw)
    if grid is None:
        h = float(np.sqrt(k.covariance[0, 0]))
        grid = np.linspace(a.min() - cut * h, a.max() + cut * h, n)
    grid = np.asarray(grid, float)
    return grid, k(grid)


# ------------------------------------------------------------------ comparisons
def hedges_g(a, b) -> float:
    a, b = clean(a), clean(b)
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return np.nan
    j = 1.0 - 3.0 / (4.0 * (na + nb) - 9.0)
    return float(j * (a.mean() - b.mean()) / sp)


TEST_NAMES = {"welch": "Welch t-test", "student": "Student t-test", "mannwhitney": "Mann-Whitney U test",
              "paired-t": "paired t-test", "wilcoxon": "Wilcoxon signed-rank test"}


def two_sample(a, b, test: str = "welch") -> dict:
    """Two independent samples (a minus b).  Two-sided."""
    a, b = clean(a), clean(b)
    out = {"test": TEST_NAMES.get(test, test), "n": [int(a.size), int(b.size)]}
    if a.size < 2 or b.size < 2:
        return {**out, "p": np.nan, "note": "fewer than 2 observations in a group"}
    if test in ("welch", "student"):
        r = st.ttest_ind(a, b, equal_var=(test == "student"))
        ci = r.confidence_interval(0.95)
        out.update(statistic=float(r.statistic), df=float(r.df), p=float(r.pvalue),
                   difference=float(a.mean() - b.mean()), ci95=[float(ci.low), float(ci.high)],
                   effect_name="Hedges g", effect=hedges_g(a, b))
    elif test == "mannwhitney":
        r = st.mannwhitneyu(a, b, alternative="two-sided")
        out.update(statistic=float(r.statistic), p=float(r.pvalue),
                   difference=float(np.median(a) - np.median(b)),
                   effect_name="rank-biserial r", effect=float(2.0 * r.statistic / (a.size * b.size) - 1.0))
    else:
        raise ValueError(f"unknown test {test!r}: welch, student or mannwhitney")
    return out


def paired(a, b, test: str = "paired-t") -> dict:
    """Paired samples (a minus b), same length, NaN pairs dropped.  Two-sided."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    out = {"test": TEST_NAMES.get(test, test), "n_pairs": int(d.size)}
    if d.size < 2:
        return {**out, "p": np.nan, "note": "fewer than 2 complete pairs"}
    m, lo, hi = mean_ci(d)
    out.update(difference=float(m), ci95=[float(lo), float(hi)])
    if test == "paired-t":
        r = st.ttest_rel(a, b)
        sd = d.std(ddof=1)
        out.update(statistic=float(r.statistic), df=float(d.size - 1), p=float(r.pvalue),
                   effect_name="Cohen d_z", effect=float(m / sd) if sd > 0 else np.nan)
    elif test == "wilcoxon":
        nz = d[d != 0]
        if nz.size < 1:
            return {**out, "p": np.nan, "note": "all differences are zero"}
        r = st.wilcoxon(a, b)
        ranks = st.rankdata(np.abs(nz))
        rb = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
        out.update(statistic=float(r.statistic), p=float(r.pvalue),
                   difference_median=float(np.median(d)),
                   effect_name="matched-pairs rank-biserial r", effect=float(rb))
    else:
        raise ValueError(f"unknown paired test {test!r}: paired-t or wilcoxon")
    return out


def omnibus(groups: list, test: str) -> dict:
    """One-way test over k > 2 groups, matching the family of the pairwise test."""
    gs = [clean(g) for g in groups if clean(g).size > 1]
    if len(gs) < 3:
        return {}
    if test == "mannwhitney":
        r = st.kruskal(*gs)
        return {"test": "Kruskal-Wallis H test", "statistic": float(r.statistic),
                "df": len(gs) - 1, "p": float(r.pvalue)}
    r = st.f_oneway(*gs)
    n = sum(g.size for g in gs)
    return {"test": "one-way ANOVA", "statistic": float(r.statistic),
            "df": [len(gs) - 1, n - len(gs)], "p": float(r.pvalue)}


def adjust(p, method: str = "holm") -> np.ndarray:
    """Multiplicity adjustment: holm, bonferroni, fdr (Benjamini-Hochberg) or none."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    m = q.size
    if m == 0 or method in (None, "none"):
        out[ok] = q
        return out
    order = np.argsort(q)
    if method == "bonferroni":
        adj = np.minimum(q * m, 1.0)
    elif method == "holm":
        adj_sorted = np.maximum.accumulate((m - np.arange(m)) * q[order])
        adj = np.empty(m)
        adj[order] = np.minimum(adj_sorted, 1.0)
    elif method in ("fdr", "bh", "fdr_bh"):
        ranked = q[order] * m / (np.arange(m) + 1)
        adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
        adj = np.empty(m)
        adj[order] = np.minimum(adj_sorted, 1.0)
    else:
        raise ValueError(f"unknown adjustment {method!r}: holm, bonferroni, fdr or none")
    out[ok] = adj
    return out


ADJUST_LABEL = {"holm": "Holm", "bonferroni": "Bonferroni", "fdr": "Benjamini-Hochberg FDR",
                "bh": "Benjamini-Hochberg FDR", "fdr_bh": "Benjamini-Hochberg FDR", "none": "none"}


# ------------------------------------------------------------------ association
def correlation(x, y, method: str = "pearson") -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = int(x.size)
    if n < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"method": method, "n": n, "r": np.nan, "p": np.nan}
    if method == "spearman":
        r, p = st.spearmanr(x, y)
        se = 1.03 / np.sqrt(n - 3) if n > 3 else np.nan     # Fieller et al. approximation
    else:
        r, p = st.pearsonr(x, y)
        se = 1.0 / np.sqrt(n - 3) if n > 3 else np.nan
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    lo, hi = (np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)) if np.isfinite(se) else (np.nan, np.nan)
    return {"method": method, "n": n, "r": float(r), "p": float(p), "ci95": [float(lo), float(hi)]}


def linfit(x, y, grid=None, level: float = 0.95) -> dict:
    """Ordinary least squares y ~ x with the confidence band of the mean response."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    if n < 3 or np.ptp(x) == 0:
        return {}
    xm = x.mean()
    sxx = float(((x - xm) ** 2).sum())
    slope = float(((x - xm) * (y - y.mean())).sum() / sxx)
    icpt = float(y.mean() - slope * xm)
    resid = y - (icpt + slope * x)
    s2 = float((resid ** 2).sum() / (n - 2))
    if grid is None:
        grid = np.linspace(x.min(), x.max(), 100)
    grid = np.asarray(grid, float)
    fit = icpt + slope * grid
    half = st.t.ppf(0.5 + level / 2.0, n - 2) * np.sqrt(s2 * (1.0 / n + (grid - xm) ** 2 / sxx))
    se_slope = np.sqrt(s2 / sxx)
    t = slope / se_slope if se_slope > 0 else np.nan
    return {"grid": grid, "fit": fit, "lo": fit - half, "hi": fit + half, "slope": slope,
            "intercept": icpt, "r2": float(1.0 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "p_slope": float(2 * st.t.sf(abs(t), n - 2)) if np.isfinite(t) else np.nan, "n": int(n)}


def perm_p(null, observed: float, tail: str = "two") -> float:
    """Permutation p from a null sample, with the +1 correction
    (Phipson & Smyth 2010): never exactly 0."""
    a = clean(null)
    if tail == "greater":
        k = np.sum(a >= observed)
    elif tail == "less":
        k = np.sum(a <= observed)
    else:
        k = np.sum(np.abs(a - a.mean()) >= abs(observed - a.mean()))
    return float((k + 1) / (a.size + 1))


# ------------------------------------------------------------------ classification
def roc_curve(y, score):
    """(fpr, tpr, auc) with y in {0, 1} (1 = positive) and higher score = more positive."""
    y = np.asarray(y, int)
    s = np.asarray(score, float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    distinct = np.r_[np.where(np.diff(s))[0], y.size - 1]
    tps = np.cumsum(y)[distinct]
    fps = 1 + distinct - tps
    P, N = y.sum(), y.size - y.sum()
    tpr = np.r_[0.0, tps / P]
    fpr = np.r_[0.0, fps / N]
    return fpr, tpr, float(_trapz(tpr, fpr))


def pr_curve(y, score):
    """(recall, precision, average precision)."""
    y = np.asarray(y, int)
    s = np.asarray(score, float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    distinct = np.r_[np.where(np.diff(s))[0], y.size - 1]
    tps = np.cumsum(y)[distinct]
    fps = 1 + distinct - tps
    precision = tps / (tps + fps)
    recall = tps / y.sum()
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return np.r_[0.0, recall], np.r_[precision[0], precision], ap


def boot_ci(y, score, func, n_boot: int = 1000, seed: int = 0, level: float = 0.95):
    """Stratified bootstrap interval of a (y, score) -> scalar metric."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    s = np.asarray(score, float)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.r_[rng.choice(pos, pos.size), rng.choice(neg, neg.size)]
        vals[b] = func(y[idx], s[idx])
    a = (1.0 - level) / 2.0
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1.0 - a))


# ------------------------------------------------------------------ time to event
def km_estimate(time, event) -> dict:
    """Kaplan-Meier estimate: distinct times, number at risk, events, S(t) and the
    Greenwood standard error of log S(t)."""
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    uniq = np.unique(t)
    n_at = np.array([(t >= u).sum() for u in uniq])
    d = np.array([((t == u) & (e == 1)).sum() for u in uniq])
    s = np.cumprod(1.0 - d / n_at)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(n_at > d, d / (n_at * (n_at - d)), 0.0)
    return {"time": uniq, "n_risk": n_at, "events": d, "surv": s, "se_log": np.sqrt(np.cumsum(term))}


def logrank(time, event, codes) -> dict:
    """k-sample log-rank test (codes = 0..k-1)."""
    t, e, g = np.asarray(time, float), np.asarray(event, int), np.asarray(codes, int)
    k = int(g.max()) + 1
    obs, exp, var = np.zeros(k), np.zeros(k), np.zeros((k, k))
    for u in np.unique(t[e == 1]):
        at = t >= u
        n = int(at.sum())
        nj = np.bincount(g[at], minlength=k).astype(float)
        dj = np.bincount(g[(t == u) & (e == 1)], minlength=k).astype(float)
        dd = dj.sum()
        obs += dj
        exp += dd * nj / n
        if n > 1:
            p = nj / n
            var += dd * (n - dd) / (n - 1) * (np.diag(p) - np.outer(p, p))
    z = (obs - exp)[:-1]
    stat = float(z @ np.linalg.solve(var[:-1, :-1], z))
    return {"test": "log-rank test", "statistic": stat, "df": k - 1, "p": float(st.chi2.sf(stat, k - 1)),
            "observed": obs.tolist(), "expected": exp.tolist()}


# ------------------------------------------------------------------ circular
def rayleigh(theta) -> dict:
    """Rayleigh test of circular uniformity (Zar's approximation of p)."""
    a = clean(theta)
    n = a.size
    c, s = np.cos(a).mean(), np.sin(a).mean()
    r = float(np.hypot(c, s))
    p = float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * r) ** 2)) - (1 + 2 * n)))
    return {"test": "Rayleigh test", "n": int(n), "mean_resultant_length": r,
            "mean_angle_rad": float(np.arctan2(s, c) % (2 * np.pi)), "z": float(n * r ** 2), "p": min(p, 1.0)}


def wilson(k, n, z: float = 1.959964):
    """Wilson score interval of a proportion k / n."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    ph = k / n
    den = 1 + z ** 2 / n
    centre = (ph + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return centre - half, centre + half
