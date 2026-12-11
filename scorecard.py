"""Small, dependency-light building blocks for a points-based credit scorecard.

Conventions used throughout
---------------------------
* ``y`` is 1 for a bad loan and 0 for a good one.
* Weight of evidence (WoE) for a bin is ln(share of goods in the bin / share of
  bads in the bin). Positive WoE means the bin is safer than average.
* Scores go up as risk goes down.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

SMOOTH = 0.5  # added to good and bad counts so empty cells do not give log(0)


# --------------------------------------------------------------------------
# Binning
# --------------------------------------------------------------------------
def numeric_edges(x: pd.Series, y: pd.Series, max_bins: int = 5,
                  min_share: float = 0.05) -> list[float]:
    """Cut points for a numeric variable, found with a shallow decision tree
    and then merged until the bad rate moves in one direction only."""
    tree = DecisionTreeClassifier(max_leaf_nodes=max_bins,
                                  min_samples_leaf=max(int(min_share * len(x)), 1),
                                  random_state=0)
    tree.fit(x.to_frame(), y)
    cuts = sorted(t for t in tree.tree_.threshold if t != -2)
    edges = [-np.inf, *cuts, np.inf]
    return _make_monotonic(x, y, edges)


def _make_monotonic(x, y, edges):
    """Merge neighbouring bins until bad rates are monotonic."""
    direction = np.sign(pd.Series(x).corr(pd.Series(y), method="spearman")) or 1
    while len(edges) > 2:
        rates = y.groupby(pd.cut(x, edges, right=False), observed=False).mean().to_numpy()
        steps = np.diff(rates) * direction
        bad_steps = np.where(steps < 0)[0]
        if len(bad_steps) == 0:
            break
        # drop the inner edge between the first pair that breaks the trend
        del edges[bad_steps[0] + 1]
    return edges


def category_groups(x: pd.Series, y: pd.Series, min_share: float = 0.05) -> dict:
    """Map each category to a group. Levels are sorted by bad rate and any
    level holding less than ``min_share`` of rows is merged into the
    neighbouring group with the closest bad rate."""
    stats = (pd.DataFrame({"x": x, "y": y}).groupby("x", observed=True)["y"]
             .agg(["mean", "size"]).sort_values("mean"))
    groups = [[lvl] for lvl in stats.index]
    sizes = list(stats["size"])
    bads = list(stats["mean"] * stats["size"])
    n = len(x)
    while len(groups) > 1 and min(sizes) < min_share * n:
        i = int(np.argmin(sizes))
        rate = bads[i] / sizes[i]
        if i == 0:
            j = 1
        elif i == len(groups) - 1:
            j = i - 1
        else:
            left, right = bads[i - 1] / sizes[i - 1], bads[i + 1] / sizes[i + 1]
            j = i - 1 if abs(rate - left) <= abs(rate - right) else i + 1
        lo, hi = sorted((i, j))
        groups[lo] += groups[hi]
        sizes[lo] += sizes[hi]
        bads[lo] += bads[hi]
        del groups[hi], sizes[hi], bads[hi]
    return {lvl: " / ".join(map(str, g)) for g in groups for lvl in g}


def fmt_edge(v: float) -> str:
    return f"{v:g}"


def apply_bins(x: pd.Series, rule) -> pd.Series:
    """Return the bin label for every value, given edges (list) or a category map (dict)."""
    if isinstance(rule, dict):
        return x.map(rule).fillna("(unseen)")
    labels = []
    for lo, hi in zip(rule[:-1], rule[1:]):
        if lo == -np.inf:
            labels.append(f"< {fmt_edge(hi)}")
        elif hi == np.inf:
            labels.append(f">= {fmt_edge(lo)}")
        else:
            labels.append(f"{fmt_edge(lo)} to < {fmt_edge(hi)}")
    return pd.cut(x, rule, right=False, labels=labels).astype(str)


# --------------------------------------------------------------------------
# Weight of evidence and information value
# --------------------------------------------------------------------------
def woe_table(bins: pd.Series, y: pd.Series) -> pd.DataFrame:
    t = pd.DataFrame({"bin": bins, "y": y}).groupby("bin", observed=True)["y"].agg(
        n="size", bads="sum")
    t["goods"] = t["n"] - t["bads"]
    good_share = (t["goods"] + SMOOTH) / (t["goods"].sum() + SMOOTH * len(t))
    bad_share = (t["bads"] + SMOOTH) / (t["bads"].sum() + SMOOTH * len(t))
    t["bad_rate"] = t["bads"] / t["n"]
    t["woe"] = np.log(good_share / bad_share)
    t["iv_part"] = (good_share - bad_share) * t["woe"]
    return t.reset_index()


def information_value(bins: pd.Series, y: pd.Series) -> float:
    return float(woe_table(bins, y)["iv_part"].sum())


# --------------------------------------------------------------------------
# Points scaling
# --------------------------------------------------------------------------
def scaling(base_score: float = 600, base_odds: float = 50, pdo: float = 20):
    """Factor and offset so that score = offset + factor * ln(good:bad odds).
    A score of ``base_score`` means odds of ``base_odds`` to 1, and every
    ``pdo`` points doubles the odds."""
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    return factor, offset


def points_table(woe_tables: dict, coefs: dict, intercept: float,
                 base_score=600, base_odds=50, pdo=20) -> pd.DataFrame:
    """Integer points for every bin of every variable in the model.

    The model is logit(P(bad)) = intercept + sum(coef_j * woe_j). Since WoE is
    ln(good/bad), the coefficients come out negative, and each bin earns
    -(coef_j * woe + intercept / k) * factor + offset / k points.
    """
    factor, offset = scaling(base_score, base_odds, pdo)
    k = len(coefs)
    rows = []
    for var, coef in coefs.items():
        for _, r in woe_tables[var].iterrows():
            pts = -(coef * r["woe"] + intercept / k) * factor + offset / k
            rows.append({"variable": var, "bin": r["bin"], "n": r["n"],
                         "bad_rate": r["bad_rate"], "woe": r["woe"],
                         "points": int(round(pts))})
    return pd.DataFrame(rows)


def score_to_pd(score, base_score=600, base_odds=50, pdo=20):
    """Probability of bad implied by a score under the scaling above."""
    factor, offset = scaling(base_score, base_odds, pdo)
    odds_good = np.exp((np.asarray(score, dtype=float) - offset) / factor)
    return 1 / (1 + odds_good)


# --------------------------------------------------------------------------
# Model checks
# --------------------------------------------------------------------------
def ks_statistic(score, y) -> tuple[float, float]:
    """Kolmogorov-Smirnov distance between good and bad score distributions,
    and the score at which it is reached."""
    d = pd.DataFrame({"s": score, "y": y}).sort_values("s")
    cum_bad = d["y"].cumsum() / d["y"].sum()
    cum_good = (1 - d["y"]).cumsum() / (1 - d["y"]).sum()
    gap = (cum_bad - cum_good).abs()
    i = gap.to_numpy().argmax()
    return float(gap.iloc[i]), float(d["s"].iloc[i])


def psi(expected, actual, n_bins: int = 10) -> float:
    """Population stability index of ``actual`` against ``expected``, using
    decile edges from ``expected``. Under 0.10 is usually read as stable."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def reason_codes(applicant_bins: dict, points: pd.DataFrame, top: int = 3) -> list[str]:
    """Characteristics where an applicant lost the most points compared with
    the best bin of that characteristic. This is the usual way adverse
    action reasons are picked from a scorecard."""
    lost = []
    for var, b in applicant_bins.items():
        sub = points[points["variable"] == var]
        got = sub.loc[sub["bin"] == b, "points"]
        if got.empty:
            continue
        lost.append((sub["points"].max() - int(got.iloc[0]), var))
    lost.sort(reverse=True)
    return [v for gap, v in lost[:top] if gap > 0]
