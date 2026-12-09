"""Step 7 - Measurement checks and single-panel figures.

How does the post-January-2024 fintech-bank differential depend on
  (a) the product perimeter (all fraud vs deposit-and-payment fraud),
  (b) the weighting implied by the estimator (OLS-FE vs PPML, with and without the two
      banks that report almost all bank deposit-side events), and
  (c) reporting visibility (near-silent vs active fintechs as the treated group)?

Inference matches Table 2: WCR with Webb weights (4,999 draws) and randomization
inference (20,000 draws for OLS-FE, 2,000 for PPML).

Outputs: results/tables/tab9_measurement_raw.csv, tab9_measurement_facts.csv,
         results/figures/Figure_1.pdf (aggregate series), Figure_2.pdf (event study).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils as U  # noqa: E402
import config as C  # noqa: E402
import figs as F  # noqa: E402

ACTIVE = {"128_3", "128_5"}          # Aval Soluciones Digitales, Coink
BIG_REPORTERS = {"1_7", "1_39"}      # Bancolombia, Davivienda
B_PPML = 2000


def ols_row(d: pd.DataFrame, yvar: str) -> dict:
    d = U.did_design(d)
    m = U.TWFE(d, yvar, ["did", "ln_cust_l1"])
    b, se, _, p = m.coef("did")
    _, _, pp = U.permutation_did(d, yvar, ["ln_cust_l1"])
    return dict(ols_beta=b, ols_se=se, ols_p_cr1=p, ols_p_wcr=m.wcr_pvalue("did"), ols_p_perm=pp,
                entities=m.ne, fintechs=int(d[d.fintech == 1].entity_id.nunique()))


def ppml_row(d: pd.DataFrame, ycol: str, B: int = B_PPML) -> dict:
    """PPML DiD with entity and month effects and log clients as exposure.
    Randomization inference follows step 6: the fintech label is re-drawn over all
    entities in the sample; entities with no events drop out of each fit."""
    ents = d.entity_id.unique()
    nf = int(d[d.fintech == 1].entity_id.nunique())
    s = d[d.groupby("entity_id")[ycol].transform("sum") > 0]
    fe = pd.concat([pd.get_dummies(s.entity_id, drop_first=True, dtype=float),
                    pd.get_dummies(s.ym, drop_first=True, dtype=float, prefix="m")], axis=1)
    X = np.column_stack([np.ones(len(s)), np.zeros(len(s)), fe.to_numpy()])
    y = s[ycol].to_numpy(float)
    offset = np.log(s.customers.to_numpy(float))
    post = s.post.to_numpy(float)
    ids = s.entity_id.to_numpy()

    def beta(flagged) -> float:
        X[:, 1] = np.isin(ids, list(flagged)) * post
        return sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit().params[1]

    obs = beta(set(d[d.fintech == 1].entity_id))
    rng = np.random.default_rng(C.SEED)
    draws = []
    for _ in range(B):
        flagged = set(rng.choice(ents, nf, replace=False))
        try:
            draws.append(beta(flagged))
        except Exception:          # separation in a placebo draw
            pass
    draws = np.array(draws)
    p = (1 + np.sum(np.abs(draws) >= abs(obs))) / (len(draws) + 1)
    return dict(ppml_beta=obs, ppml_p_perm=p, ppml_draws=len(draws), ppml_entities=int(s.entity_id.nunique()),
                ppml_fintechs=int(s[s.fintech == 1].entity_id.nunique()))


def facts(df: pd.DataFrame) -> pd.DataFrame:
    banks, fin = df[df.fintech == 0], df[df.fintech == 1]
    year = df.ym // 100
    out = {}
    big = banks[banks.entity_id.isin(BIG_REPORTERS)]
    out["bank_deposit_events_share_two_largest_pct"] = 100 * big.fraud_liab.sum() / banks.fraud_liab.sum()
    for yr in (2023, 2024):
        out[f"two_largest_deposit_events_{yr}"] = big[big.ym // 100 == yr].fraud_liab.sum()
        out[f"fintech_rate_pre_{yr}"] = (fin[fin.ym // 100 == yr].fraud / fin[fin.ym // 100 == yr].customers * 1e5).mean()
        out[f"bank_rate_{yr}"] = (banks[banks.ym // 100 == yr].fraud / banks[banks.ym // 100 == yr].customers * 1e5).mean()
    for m in (202312, 202401):
        out[f"bank_events_{m}"] = banks[banks.ym == m].fraud.sum()
        out[f"bank_credit_events_{m}"] = banks[banks.ym == m].fraud_asset.sum()
    ent = banks.assign(yr=banks.ym // 100).groupby(["entity_id", "yr"]).fraud_asset.mean().unstack()
    out["banks_with_more_credit_fraud_2024_pct"] = 100 * (ent[2024] > ent[2023]).mean()
    for name, g in (("bank", banks), ("fintech", fin)):
        e = g.groupby("entity_id")[["fraud_liab", "fraud"]].sum()
        out[f"{name}_median_entity_deposit_share_pct"] = 100 * (e.fraud_liab / e.fraud)[e.fraud > 0].median()
        out[f"{name}_zero_deposit_months_pct"] = 100 * (g.fraud_liab == 0).mean()
        out[f"{name}_zero_months_pct"] = 100 * (g.fraud == 0).mean()
    out["banks_without_deposit_events"] = int((banks.groupby("entity_id").fraud_liab.sum() == 0).sum())
    full = U.load_panel(start=(2021, 1), end=(2022, 12))
    for f, name in ((0, "bank"), (1, "fintech")):
        s = full[full.fintech == f]
        for yr in (2021, 2022):
            out[f"{name}_rate_{yr}"] = s[s.ym // 100 == yr].rate.mean()
    # 2023-only linear trend of the active-fintech gap (quoted in the text)
    e = df[(df.post == 0) & ((df.fintech == 0) | df.entity_id.isin(ACTIVE))].copy()
    e["f_t"] = e.fintech * e.t
    m = U.TWFE(e, "y", ["f_t", "ln_cust_l1"])
    out["active_pretrend_2023"] = m.coef("f_t")[0]
    out["active_pretrend_2023_p_wcr"] = m.wcr_pvalue("f_t", B=2999)
    return pd.DataFrame({"fact": list(out), "value": list(out.values())})


def figures() -> None:
    plt.rcParams.update(F.RC)
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    F.plot_agg_series(ax, U.load_raw_panel(), title="", labels=False)
    fig.savefig(C.FIGURES / "Figure_1.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    F.plot_event_study(ax, pd.read_csv(C.TABLES / "eventstudy_all_raw.csv"), title="")
    fig.savefig(C.FIGURES / "Figure_2.pdf")
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore")
    figures()
    df = U.load_panel()
    df["y_dep"] = np.log1p(df.fraud_liab / df.customers * 1e5)
    facts(df).to_csv(C.TABLES / "tab9_measurement_facts.csv", index=False)

    banks = df.fintech == 0
    samples = {
        "baseline": df,
        "excl_big": df[~df.entity_id.isin(BIG_REPORTERS)],
        "silent": df[banks | ~df.entity_id.isin(ACTIVE)],
        "active": df[banks | df.entity_id.isin(ACTIVE)],
    }
    rows = []
    for sname, d in samples.items():
        for perimeter, yvar, ycol in (("all", "y", "fraud"), ("deposit", "y_dep", "fraud_liab")):
            row = dict(sample=sname, perimeter=perimeter, **ols_row(d, yvar))
            if sname != "silent":      # near-silent SEDPEs have too few events for PPML
                row.update(ppml_row(d, ycol))
            rows.append(row)
            print(sname, perimeter, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(C.TABLES / "tab9_measurement_raw.csv", index=False)


if __name__ == "__main__":
    main()
