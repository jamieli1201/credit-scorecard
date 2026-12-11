"""Build a points-based credit scorecard on the German Credit data.

Run:  python build.py
Writes tables to output/ and figures to the repo root.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

import scorecard as sc

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
SEED = 42
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20
MIN_IV = 0.02

NAMES = {
    "status_of_existing_checking_account": "checking_account",
    "duration_in_month": "duration_months",
    "credit_history": "credit_history",
    "purpose": "purpose",
    "credit_amount": "credit_amount",
    "savings_account_and_bonds": "savings",
    "present_employment_since": "employment_length",
    "installment_rate_in_percentage_of_disposable_income": "installment_rate",
    "personal_status_and_sex": "personal_status_sex",
    "other_debtors_or_guarantors": "guarantors",
    "present_residence_since": "years_at_residence",
    "property": "property",
    "age_in_years": "age",
    "other_installment_plans": "other_installment_plans",
    "housing": "housing",
    "number_of_existing_credits_at_this_bank": "credits_at_bank",
    "job": "job",
    "number_of_people_being_liable_to_provide_maintenance_for": "dependents",
    "telephone": "telephone",
    "foreign_worker": "foreign_worker",
}
LABELS = {
    "checking_account": "Checking account balance",
    "duration_months": "Loan length (months)",
    "credit_history": "Credit history",
    "purpose": "Loan purpose",
    "credit_amount": "Loan amount",
    "savings": "Savings",
    "employment_length": "Time in current job",
    "installment_rate": "Installment as % of income",
    "guarantors": "Co-applicant or guarantor",
    "years_at_residence": "Years at current address",
    "property": "Most valuable property",
    "other_installment_plans": "Other installment plans",
    "housing": "Housing",
    "credits_at_bank": "Existing credits at this bank",
    "job": "Job type",
    "dependents": "Number of dependents",
    "telephone": "Registered telephone",
}
# Left out on purpose: sex and marital status, age, and foreign-worker status.
# U.S. fair lending rules (ECOA / Regulation B) bar or tightly restrict using
# these, so a scorecard meant for real decisions should not lean on them.
EXCLUDED = ["personal_status_sex", "age", "foreign_worker"]

# chart style shared by all figures
BLUE, RED, GREY = "#2F5D8A", "#C0533A", "#8A8F98"
plt.rcParams.update({
    "font.family": "Inter", "font.size": 11, "axes.titlesize": 15,
    "axes.titlelocation": "left", "axes.titlepad": 14,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#D8DBE0",
    "axes.grid": True, "grid.color": "#ECEEF1", "grid.linewidth": 0.9,
    "xtick.color": "#5B6270", "ytick.color": "#5B6270",
    "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.labelcolor": "#222", "axes.axisbelow": True, "figure.dpi": 150, "savefig.dpi": 150,
})


def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "german_credit.csv").rename(columns=NAMES)
    df["bad"] = (df.pop("creditability") == "bad").astype(int)
    df.insert(0, "id", np.arange(1, len(df) + 1))
    return df


def fit_bins(train: pd.DataFrame, candidates: list[str]) -> dict:
    rules = {}
    for v in candidates:
        if pd.api.types.is_numeric_dtype(train[v]):
            rules[v] = sc.numeric_edges(train[v], train["bad"])
        else:
            rules[v] = sc.category_groups(train[v], train["bad"])
    return rules


def to_woe(df, rules, tables, variables):
    out = pd.DataFrame(index=df.index)
    for v in variables:
        bins = sc.apply_bins(df[v], rules[v])
        out[v] = bins.map(tables[v].set_index("bin")["woe"]).fillna(0.0)
    return out


def select_and_fit(X: pd.DataFrame, y: pd.Series):
    """Logistic regression on WoE inputs. Drops a variable if its coefficient
    has the wrong sign (a sign of overlap with other inputs) or p > 0.10."""
    cols = list(X.columns)
    dropped = []
    while True:
        model = sm.Logit(y, sm.add_constant(X[cols])).fit(disp=False)
        coefs, pvals = model.params.drop("const"), model.pvalues.drop("const")
        wrong = coefs[coefs > 0]
        if len(wrong):
            v = wrong.index[0]
            dropped.append((v, "wrong sign"))
        elif pvals.max() > 0.10:
            v = pvals.idxmax()
            dropped.append((v, f"p = {pvals[v]:.2f}"))
        else:
            return model, cols, dropped
        cols.remove(v)


def score(df, rules, points, variables) -> pd.Series:
    total = pd.Series(0, index=df.index)
    for v in variables:
        bins = sc.apply_bins(df[v], rules[v])
        pts = points[points["variable"] == v].set_index("bin")["points"]
        total += bins.map(pts).fillna(pts.min()).astype(int)
    return total


def bin_order_key(label: str) -> float:
    """Sort numeric bins by their lower edge; categorical groups go last."""
    if label.startswith("< "):
        return -np.inf
    m = re.match(r"^(>= )?(-?[\d.]+)( to < [\d.]+)?$", label)
    return float(m.group(2)) if m else np.nan


def bootstrap_auc(y, s, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def run_sql(con, name):
    text = (ROOT / "bands.sql").read_text()
    m = re.search(rf"-- name: {name}\n(.*?)(?=\n-- name:|\Z)", text, re.S)
    body = "\n".join(l for l in m.group(1).splitlines() if not l.lstrip().startswith("--"))
    return con.execute(body).df()


def main():
    df = load()
    candidates = [v for v in LABELS]  # everything except the excluded columns
    train, test = train_test_split(df, test_size=0.3, stratify=df["bad"], random_state=SEED)

    # 1. bins, WoE and information value, all learned on the training set only
    rules = fit_bins(train, candidates)
    tables = {v: sc.woe_table(sc.apply_bins(train[v], rules[v]), train["bad"]) for v in candidates}
    iv = (pd.Series({v: t["iv_part"].sum() for v, t in tables.items()}, name="iv")
          .sort_values(ascending=False).rename_axis("variable").reset_index())
    iv["label"] = iv["variable"].map(LABELS)
    iv.to_csv(OUT / "information_value.csv", index=False, float_format="%.4f")

    # 2. logistic regression on WoE
    keep = list(iv.loc[iv["iv"] >= MIN_IV, "variable"])
    Xtr = to_woe(train, rules, tables, keep)
    model, final_vars, dropped = select_and_fit(Xtr, train["bad"])
    coefs = model.params.drop("const").to_dict()

    # 3. points
    points = sc.points_table(tables, coefs, model.params["const"], BASE_SCORE, BASE_ODDS, PDO)
    points["label"] = points["variable"].map(LABELS)
    points["_k"] = points["bin"].map(bin_order_key)
    points = (points.sort_values(["variable", "_k", "points"], ascending=[True, True, False], na_position="last")
              .drop(columns="_k"))
    points["variable"] = pd.Categorical(points["variable"], final_vars, ordered=True)
    points = points.sort_values("variable", kind="stable")
    points["variable"] = points["variable"].astype(str)
    points.to_csv(OUT / "points_table.csv", index=False, float_format="%.4f")

    df["score"] = score(df, rules, points, final_vars)
    df["sample"] = np.where(df["id"].isin(test["id"]), "test", "train")
    df["pd_model"] = sc.score_to_pd(df["score"], BASE_SCORE, BASE_ODDS, PDO)
    tr, te = df[df["sample"] == "train"], df[df["sample"] == "test"]

    # 4. checks
    auc_tr = roc_auc_score(tr["bad"], -tr["score"])
    auc_te = roc_auc_score(te["bad"], -te["score"])
    lo, hi = bootstrap_auc(te["bad"], -te["score"])
    ks_tr, _ = sc.ks_statistic(tr["score"], tr["bad"])
    ks_te, ks_at = sc.ks_statistic(te["score"], te["bad"])
    stability = sc.psi(tr["score"], te["score"])

    # benchmarks on the same candidate columns, no binning
    cats = [v for v in candidates if not pd.api.types.is_numeric_dtype(df[v])]
    nums = [v for v in candidates if v not in cats]
    onehot = make_pipeline(
        ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cats)], remainder="passthrough"),
        LogisticRegression(max_iter=5000, C=1.0))
    onehot.fit(train[candidates], train["bad"])
    auc_lr = roc_auc_score(test["bad"], onehot.predict_proba(test[candidates])[:, 1])
    gbm = make_pipeline(
        ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats)],
                          remainder="passthrough"),
        HistGradientBoostingClassifier(categorical_features=list(range(len(cats))),
                                       max_depth=3, learning_rate=0.05, max_iter=300, random_state=SEED))
    gbm.fit(train[candidates], train["bad"])
    auc_gbm = roc_auc_score(test["bad"], gbm.predict_proba(test[candidates])[:, 1])

    # 5. SQL: gains table and cutoff strategy
    con = duckdb.connect()
    con.register("scored", df[["id", "sample", "score", "pd_model", "bad"]])
    gains = run_sql(con, "gains_table")
    cutoffs = run_sql(con, "cutoff_strategy")
    gains.to_csv(OUT / "gains_table_test.csv", index=False, float_format="%.4f")
    cutoffs.to_csv(OUT / "cutoff_strategy.csv", index=False, float_format="%.4f")
    df[["id", "sample", "score", "pd_model", "bad"]].to_csv(
        OUT / "scored_applicants.csv", index=False, float_format="%.4f")

    # 6. reason codes for the three lowest-scoring test applicants
    examples = []
    for _, r in te.nsmallest(3, "score").iterrows():
        bins = {v: sc.apply_bins(pd.Series([r[v]]), rules[v]).iloc[0] for v in final_vars}
        reasons = sc.reason_codes(bins, points)
        examples.append({"id": int(r["id"]), "score": int(r["score"]), "bad": int(r["bad"]),
                         "reasons": [LABELS[v] for v in reasons],
                         "details": [f"{LABELS[v]}: {bins[v]}" for v in reasons]})
    pd.DataFrame(examples).to_csv(OUT / "reason_code_examples.csv", index=False)

    metrics = {
        "rows": len(df), "train": len(tr), "test": len(te),
        "bad_rate": round(df["bad"].mean(), 4),
        "variables_in_model": final_vars,
        "dropped_in_fit": dropped,
        "excluded_on_purpose": EXCLUDED,
        "auc_train": round(auc_tr, 3), "auc_test": round(auc_te, 3),
        "auc_test_95ci": [round(lo, 3), round(hi, 3)],
        "gini_test": round(2 * auc_te - 1, 3),
        "ks_train": round(ks_tr, 3), "ks_test": round(ks_te, 3), "ks_test_at_score": ks_at,
        "psi_train_vs_test": round(stability, 4),
        "benchmark_auc_test": {"logistic_one_hot": round(auc_lr, 3),
                               "gradient_boosting": round(auc_gbm, 3)},
        "score_range": [int(df["score"].min()), int(df["score"].max())],
        "scaling": {"base_score": BASE_SCORE, "base_odds": BASE_ODDS, "pdo": PDO},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # inputs for the cutoff simulator (github.com/jamieli1201/loan-cutoff-simulator)
    sim = {"source": "German Credit scorecard, all 1,000 applicants",
           "scaling": metrics["scaling"], "sample_bad_rate": metrics["bad_rate"],
           "scores": sorted(int(s) for s in df["score"])}
    (OUT / "simulator_inputs.json").write_text(json.dumps(sim))

    make_figures(iv, df, te, gains, ks_te, ks_at, final_vars)
    print(json.dumps(metrics, indent=2))


def make_figures(iv, df, te, gains, ks_te, ks_at, final_vars):
    # Figure 1: information value
    d = iv.sort_values("iv")
    fig, ax = plt.subplots(figsize=(7, 5.2))
    colors = [BLUE if v in final_vars else "#B9C3CF" for v in d["variable"]]
    ax.barh(d["label"], d["iv"], color=colors, height=0.65)
    ax.axvline(MIN_IV, color=GREY, lw=1, ls="--")
    ax.text(MIN_IV + 0.004, -0.9, "0.02 cutoff", color=GREY, fontsize=9, va="bottom")
    fig.suptitle("Checking account balance carries the most signal", x=0.025, ha="left", fontsize=15)
    ax.set_xlabel("Information value (training set)")
    ax.grid(axis="y", visible=False)
    ax.text(0.99, 0.08, "Blue: in the final model", transform=ax.transAxes,
            ha="right", color=BLUE, fontsize=9.5)
    ax.text(0.99, 0.03, "Grey: below the cutoff or dropped in fitting", transform=ax.transAxes,
            ha="right", color=GREY, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(ROOT / "fig1_information_value.png")
    plt.close(fig)

    # Figure 2: score distributions for goods and bads, test set
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bins = np.arange(te["score"].min() // 10 * 10, te["score"].max() + 20, 10)
    for flag, col, lab in [(0, BLUE, "Good loans"), (1, RED, "Bad loans")]:
        vals = te.loc[te["bad"] == flag, "score"]
        ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.28, color=col)
        ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.8, color=col, label=lab)
    ax.axvline(ks_at, color="#222", lw=1, ls="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.text(ks_at + 4, ax.get_ylim()[1] * 0.97, f"Widest gap between the two\n(KS {ks_te:.2f}) at {ks_at:.0f} points",
            fontsize=9.5, va="top")
    ax.set_title("Bad loans sit lower on the score scale")
    ax.set_xlabel("Score (300 held-out applicants)")
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "fig2_score_distribution.png")
    plt.close(fig)

    # Figure 3: bad rate by score decile, test set (also the card image on my site)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(gains))
    ax.bar(x, gains["observed_bad_rate"], color=BLUE, width=0.62, label="Observed")
    ax.plot(x, gains["predicted_bad_rate"], color=RED, marker="o", ms=4.5, lw=1.6,
            label="Predicted by the score")
    for i, r in gains.iterrows():
        v = r["observed_bad_rate"]
        if v >= 0.08:
            ax.text(i, 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=9, color="white")
        else:
            ax.text(i, max(v, r["predicted_bad_rate"]) + 0.02, f"{v:.0%}", ha="center",
                    va="bottom", fontsize=9)
    ax.set_xticks(x, [f"{int(a)}–{int(b)}" for a, b in zip(gains["min_score"], gains["max_score"])],
                  rotation=0, fontsize=8.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylim(0, max(gains["observed_bad_rate"].max(), gains["predicted_bad_rate"].max()) + 0.1)
    ax.set_title("Bad rate falls as the score rises")
    ax.set_xlabel("Score decile (300 held-out applicants)")
    ax.set_ylabel("Bad rate")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "fig3_bad_rate_by_score.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
