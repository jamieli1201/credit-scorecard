"""Quick checks on the scorecard building blocks. Run: python -m pytest -q"""

import numpy as np
import pandas as pd

import scorecard as sc


def test_woe_sign_and_iv():
    # bin A is safer than bin B, so A gets positive WoE and B negative
    bins = pd.Series(["A"] * 100 + ["B"] * 100)
    y = pd.Series([0] * 90 + [1] * 10 + [0] * 50 + [1] * 50)
    t = sc.woe_table(bins, y).set_index("bin")
    assert t.loc["A", "woe"] > 0 > t.loc["B", "woe"]
    assert sc.information_value(bins, y) > 0.3


def test_iv_is_zero_without_signal():
    bins = pd.Series(["A", "B"] * 200)
    y = pd.Series([0, 0, 1, 1] * 100)
    assert abs(sc.information_value(bins, y)) < 1e-9


def test_numeric_bins_are_monotonic():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.uniform(0, 100, 5000))
    y = pd.Series((rng.uniform(size=5000) < 0.05 + x / 250).astype(int))
    edges = sc.numeric_edges(x, y)
    rates = y.groupby(pd.cut(x, edges, right=False), observed=False).mean()
    assert (np.diff(rates.to_numpy()) >= 0).all()


def test_small_categories_get_merged():
    x = pd.Series(["a"] * 480 + ["b"] * 500 + ["c"] * 20)
    y = pd.Series([0] * 400 + [1] * 80 + [0] * 300 + [1] * 200 + [0] * 12 + [1] * 8)
    groups = sc.category_groups(x, y, min_share=0.05)
    assert groups["c"] == groups["b"]  # c has a bad rate close to b's
    assert groups["a"] != groups["b"]


def test_scaling_hits_base_and_doubles_every_pdo():
    factor, offset = sc.scaling(600, 50, 20)
    assert np.isclose(offset + factor * np.log(50), 600)
    assert np.isclose(offset + factor * np.log(100), 620)
    assert np.isclose(sc.score_to_pd(600), 1 / 51)


def test_ks_and_psi():
    y = np.array([1] * 50 + [0] * 50)
    perfect = np.r_[np.arange(50), np.arange(100, 150)]
    assert np.isclose(sc.ks_statistic(perfect, y)[0], 1.0)
    rng = np.random.default_rng(1)
    a = rng.normal(500, 40, 5000)
    assert sc.psi(a, rng.normal(500, 40, 5000)) < 0.02
    assert sc.psi(a, rng.normal(540, 40, 5000)) > 0.25


def test_reason_codes_pick_biggest_point_losses():
    points = pd.DataFrame({
        "variable": ["v1", "v1", "v2", "v2", "v3", "v3"],
        "bin": ["good", "bad", "good", "bad", "good", "bad"],
        "points": [80, 30, 60, 50, 70, 40],
    })
    reasons = sc.reason_codes({"v1": "bad", "v2": "bad", "v3": "good"}, points)
    assert reasons == ["v1", "v2"]  # lost 50 and 10 points; v3 lost nothing
