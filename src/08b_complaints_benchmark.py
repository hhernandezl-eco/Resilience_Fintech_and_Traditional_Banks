"""Step 8b - Benchmarking recorded fraud against customer complaints (2023-2024), plus the pandemic episode.

Outputs (results/tables): t8_step.csv, t8_did.csv, t8_regimes.csv, t8_pandemic.csv ; figures: Figure_3.pdf, Figure_4.pdf
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils as U, config as C
warnings.filterwarnings("ignore")
B_WCR, B_PERM = 2999, 10000

def load():
    d = U.load_panel()
    c = pd.read_csv(C.DATA_PROC / "complaints_panel_2023_2024.csv")
    d = d.merge(c, on=["entity_id", "ym"], how="left")
    for v in [x for x in c.columns if x.startswith("compl")]:
        d[v] = d[v].fillna(0)
    for v, r in [("compl_fraudlike", "r_compl"), ("compl_fraudlike_ext", "r_compl_ext"), ("compl_unrec", "r_unrec")]:
        d[r] = d[v] / d.customers * 1e5
    d["y_rec"] = np.log1p(d.rate)
    d["y_compl"] = np.log1p(d.r_compl)
    d["y_ext"] = np.log1p(d.r_compl_ext)
    d["y_cap"] = np.log1p(d.fraud) - np.log1p(d.compl_fraudlike)       # capture ratio (log)
    d["tx_rate"] = d.fraud / d.digital_txn * 1e6 if "digital_txn" in d else np.nan
    return d

def did(d, y, label):
    d = U.did_design(d); m = U.TWFE(d, y, ["did", "ln_cust_l1"])
    b, se, _, p = m.coef("did"); _, _, pp = U.permutation_did(d, y, ["ln_cust_l1"], B=B_PERM)
    return dict(outcome=label, beta=b, se=se, p_cr1=p, p_wcr=m.wcr_pvalue("did", B=B_WCR), p_perm=pp,
                n_ent=m.ne, n_fin=int(d[d.fintech == 1].entity_id.nunique()))

def step(d, y, label, group, w=6):
    """Entity-FE regression of y on Post and a linear trend in a +-w-month window around Jan 2024."""
    s = d[(d.k >= -w) & (d.k < w)].copy()
    if group != "All": s = s[s.group == group]
    s["post"] = (s.k >= 0).astype(float); s["kk"] = s.k.astype(float)
    # entity FE only (time effects would absorb the step)
    for v in [y, "post", "kk"]:
        s[v + "_d"] = s[v] - s.groupby("entity_id")[v].transform("mean")
    import statsmodels.api as sm
    r = sm.OLS(s[y + "_d"], s[["post_d", "kk_d"]]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.entity_id)[0]})
    return dict(sample=group, outcome=label, window=w, step=r.params["post_d"], se=r.bse["post_d"], p=r.pvalues["post_d"], n_ent=s.entity_id.nunique())

def main():
    d = load()
    d["ln_rec"] = np.log1p(d.fraud); d["ln_compl"] = np.log1p(d.compl_fraudlike); d["ln_ext"] = np.log1p(d.compl_fraudlike_ext)
    d["ln_rcr"] = d.ln_rec - d.ln_compl; d["ln_unrecc"] = np.log1p(d.compl_unrec); d["ln_all"] = np.log1p(d.compl_all)
    # ---- A. Step test
    rows = []
    for g in ["Bank", "Fintech"]:
        for y, l in [("ln_rec", "Recorded fraud events"), ("ln_compl", "Fraud-related complaints"), ("ln_ext", "Fraud-related complaints lodged with SFC/ombudsman"), ("ln_all", "All complaints"), ("ln_rcr", "Records-to-complaints ratio")]:
            rows.append(step(d, y, l, g, 6))
    rows.append(step(d, "ln_rec", "Recorded fraud events", "Bank", 3)); rows.append(step(d, "ln_compl", "Fraud-related complaints", "Bank", 3))
    T = pd.DataFrame(rows); T.to_csv(C.TABLES / "t8_step.csv", index=False); print(T.round(3).to_string())
    # ---- B. DiD on records, complaints, capture
    rows = []
    for y, l in [("y_rec", "Recorded fraud"), ("y_compl", "Fraud-related complaints"), ("y_ext", "Complaints lodged with SFC/ombudsman"), ("y_cap", "Capture ratio (records / complaints)")]:
        rows.append(did(d, y, l)); print(rows[-1])
    act = d[d.entity_id.isin(["128_3", "128_5"]) | (d.fintech == 0)]
    for y, l in [("y_rec", "Recorded fraud (active fintechs)"), ("y_compl", "Complaints (active fintechs)"), ("y_cap", "Capture ratio (active fintechs)")]:
        rows.append(did(act, y, l)); print(rows[-1])
    pd.DataFrame(rows).to_csv(C.TABLES / "t8_did.csv", index=False)
    # ---- C. Reporting regimes by fintech and year
    d["yr"] = d.ym // 100
    g = d.groupby(["group", "entity", "entity_id", "yr"]).agg(rec=("fraud", "sum"), compl=("compl_fraudlike", "sum"), ext=("compl_fraudlike_ext", "sum"),
        clients=("customers", "median"), tx=("digital_txn", "median")).reset_index()
    g["rec_per100k"] = g.rec / g.clients * 1e5; g["compl_per100k"] = g.compl / g.clients * 1e5; g["capture"] = g.rec / g.compl.replace(0, np.nan)
    g[g.group == "Fintech"].to_csv(C.TABLES / "t8_regimes.csv", index=False); print(g[g.group == "Fintech"].round(2).to_string())
    G = d.groupby(["group", "yr"]).agg(rec=("fraud", "sum"), compl=("compl_fraudlike", "sum")).reset_index(); G["capture"] = G.rec / G.compl
    print(G)
    # ---- D. Transaction-based exposure (records per million digital transactions)
    dt = d[(d.digital_txn > 0)].copy(); dt["y_tx"] = np.log1p(dt.fraud / dt.digital_txn * 1e6)
    dt["y_ctx"] = np.log1p(dt.compl_fraudlike / dt.digital_txn * 1e6)
    r2 = [did(dt, "y_tx", "Recorded fraud per million digital transactions"), did(dt, "y_ctx", "Complaints per million digital transactions")]
    pd.DataFrame(r2).to_csv(C.TABLES / "t8_did_tx.csv", index=False); print(pd.DataFrame(r2).round(3))
    # ---- Figure 3: banks records vs complaints; fintechs
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    b = d[d.group == "Bank"].groupby("ym")[["fraud", "compl_fraudlike", "compl_fraudlike_ext"]].sum()
    x = pd.to_datetime(b.index.astype(str), format="%Y%m")
    ax[0].plot(x, b.fraud / 1e3, color="#c0392b", lw=2, label="Recorded fraud events (entity reports)")
    ax[0].plot(x, b.compl_fraudlike / 1e3, color="#1f4e79", lw=2, label="Fraud-related customer complaints")
    ax[0].plot(x, b.compl_fraudlike_ext / 1e3, color="#1f4e79", lw=1.2, ls="--", label="  of which lodged with SFC/ombudsman")
    ax[0].axvline(pd.Timestamp("2024-01-01"), color="k", ls=":", lw=1); ax[0].set_title("(a) Banks: thousands per month", fontsize=10); ax[0].legend(fontsize=7.5, frameon=False); ax[0].spines[["top", "right"]].set_visible(False)
    cols = {"128_3": "#2e7d32", "128_5": "#e67e22", "128_1": "#7f8c8d", "128_2": "#9b59b6", "128_6": "#95a5a6"}
    for eid, gg in d[d.group == "Fintech"].groupby("entity_id"):
        gg = gg.sort_values("ym"); xx = pd.to_datetime(gg.ym.astype(str), format="%Y%m")
        if gg.fraud.sum() + gg.compl_fraudlike.sum() < 5: continue
        ax[1].plot(xx, gg.fraud + 1, lw=2, label=gg.entity.iloc[0].split(" S")[0] + " (records)")
        ax[1].plot(xx, gg.compl_fraudlike + 1, lw=1.2, ls="--", label=gg.entity.iloc[0].split(" S")[0] + " (complaints)")
    ax[1].set_yscale("log"); ax[1].axvline(pd.Timestamp("2024-01-01"), color="k", ls=":", lw=1); ax[1].set_title("(b) Fintechs with any fraud signal: events + 1, log scale", fontsize=10)
    ax[1].legend(fontsize=7, frameon=False, ncol=2); ax[1].spines[["top", "right"]].set_visible(False)
    for a in ax:
        a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); a.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        a.set_xlim(pd.Timestamp('2022-12-01'), pd.Timestamp('2025-02-01'))
    plt.tight_layout(); C.FIGURES.mkdir(parents=True, exist_ok=True); plt.savefig(C.FIGURES / "Figure_3.pdf"); plt.savefig(C.FIGURES / "Figure_3.png", dpi=150); plt.close()
    # ---- E. Pandemic episode (2019-2022, legacy taxonomy)
    p = U.load_panel(start=(2019, 1), end=(2022, 12))
    p["t"] = p.t.astype(int)
    gm = p.groupby(["group", "ym"]).agg(f=("fraud", "sum"), c=("customers", "sum")).reset_index(); gm["r"] = gm.f / gm.c * 1e5
    bank = p[p.group == "Bank"].copy(); bank["pre"] = (bank.ym < 202003).astype(int)
    rows = []
    import statsmodels.api as sm
    for w in [6, 12]:
        s = bank[(bank.ym >= 202003 - (w if w < 3 else 0)) | True]
        s = bank[(bank.t >= bank.t[bank.ym == 202003].iloc[0] - w) & (bank.t < bank.t[bank.ym == 202003].iloc[0] + w)].copy()
        s["post"] = (s.ym >= 202003).astype(float); s["kk"] = (s.t - s.t[s.ym == 202003].iloc[0]).astype(float); s["y"] = np.log1p(s.rate)
        for v in ["y", "post", "kk"]: s[v + "_d"] = s[v] - s.groupby("entity_id")[v].transform("mean")
        r = sm.OLS(s.y_d, s[["post_d", "kk_d"]]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.entity_id)[0]})
        rows.append(dict(window=w, step=r.params["post_d"], se=r.bse["post_d"], p=r.pvalues["post_d"], n_ent=s.entity_id.nunique()))
    pd.DataFrame(rows).to_csv(C.TABLES / "t8_pandemic.csv", index=False); print(pd.DataFrame(rows))
    yr = p.assign(yr=p.ym // 100).groupby(["group", "yr"]).agg(f=("fraud", "sum"), c=("customers", "sum"), n=("entity_id", "nunique")).reset_index(); yr["per100k_month"] = yr.f / yr.c * 1e5; print(yr)
    gm.to_csv(C.TABLES / "t8_pandemic_series.csv", index=False)

if __name__ == "__main__":
    main()
