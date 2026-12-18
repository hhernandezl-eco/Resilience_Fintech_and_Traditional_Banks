"""Step 8c - Validity checks for the complaints benchmark, and Figure 4 (pandemic episode).
Outputs: t8_validity.csv, t8_fraudshare.csv, Figure_4.pdf"""
from __future__ import annotations
import sys, warnings, importlib.util
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils as U, config as C
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent / "08b_complaints_benchmark.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
spec7 = importlib.util.spec_from_file_location("m7", Path(__file__).resolve().parent / "07_measurement_checks.py"); m7 = importlib.util.module_from_spec(spec7); spec7.loader.exec_module(m7)

d = b.load()
d["nonfraud"] = (d.compl_all - d.compl_fraudlike).clip(lower=0)
d["y_nf"] = np.log1p(d.nonfraud / d.customers * 1e5)
d["y_all"] = np.log1p(d.compl_all / d.customers * 1e5)
rows = [b.did(d, "y_nf", "Placebo: non-fraud complaints per 100k clients"), b.did(d, "y_all", "All complaints per 100k clients")]
# pre-trend in complaints: Fintech x linear trend, pre-period only
pre = d[d.post == 0].copy(); pre["tr"] = pre.k.astype(float); pre["fx"] = pre.fintech * pre.tr
for y, l in [("y_compl", "Complaints, pre-trend (fintech x month)"), ("y_rec", "Records, pre-trend (fintech x month)")]:
    m = U.TWFE(pre, y, ["fx", "ln_cust_l1"]); bb, se, _, p = m.coef("fx")
    rows.append(dict(outcome=l, beta=bb, se=se, p_cr1=p, p_wcr=m.wcr_pvalue("fx", B=2999), p_perm=np.nan, n_ent=m.ne, n_fin=5))
# PPML on complaint counts
dd = d.copy(); r = m7.ppml_row(dd, "compl_fraudlike", B=1000)
rows.append(dict(outcome="PPML: fraud-related complaints (count-weighted)", beta=r["ppml_beta"], se=np.nan, p_cr1=np.nan, p_wcr=np.nan, p_perm=r["ppml_p_perm"], n_ent=r["ppml_entities"], n_fin=r["ppml_fintechs"]))
r = m7.ppml_row(dd, "fraud", B=1000)
rows.append(dict(outcome="PPML: recorded fraud (count-weighted)", beta=r["ppml_beta"], se=np.nan, p_cr1=np.nan, p_wcr=np.nan, p_perm=r["ppml_p_perm"], n_ent=r["ppml_entities"], n_fin=r["ppml_fintechs"]))
# excluding the two big reporters
ex = d[~d.entity_id.isin(["1_7", "1_39"])]
rows.append(b.did(ex, "y_compl", "Complaints, excluding Bancolombia and Davivienda")); rows.append(b.did(ex, "y_cap", "Capture ratio, excluding Bancolombia and Davivienda"))
V = pd.DataFrame(rows); V.to_csv(C.TABLES / "t8_validity.csv", index=False); print(V.round(3).to_string())
# fraud share of all complaints
f = d.groupby(["group", "entity"]).agg(all=("compl_all", "sum"), fr=("compl_fraudlike", "sum"), clients=("customers", "median")).reset_index()
f["fraud_share"] = f.fr / f["all"]; f["all_per100k"] = f["all"] / f.clients * 1e5
f.to_csv(C.TABLES / "t8_fraudshare.csv", index=False); print(f[f.group == "Fintech"].round(3).to_string()); print(f[f.group == "Bank"].fraud_share.describe())
# Figure 4: pandemic episode, 2019-2024 bank vs fintech records per 100k clients
p = U.load_panel(start=(2019, 1), end=(2024, 12))
g = p.groupby(["group", "ym"]).agg(f=("fraud", "sum"), c=("customers", "sum")).reset_index(); g["r"] = g.f / g.c * 1e5
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for grp, col in [("Bank", "#c0392b"), ("Fintech", "#2e7d32")]:
    s = g[g.group == grp]; x = pd.to_datetime(s.ym.astype(str), format="%Y%m")
    ax.plot(x, s.r.clip(lower=0.01), color=col, lw=1.8, label=grp + "s")
ax.set_yscale("log"); ax.set_ylabel("Recorded fraud events per 100,000 clients (log)")
for dt, lab in [("2020-03-01", "COVID-19\nlockdown"), ("2023-01-01", "New\ntaxonomy"), ("2024-01-01", "Jan 2024\nstep")]:
    ax.axvline(pd.Timestamp(dt), color="k", ls=":", lw=1); ax.text(pd.Timestamp(dt), ax.get_ylim()[1] * 0.6, lab, fontsize=7, ha="right")
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False); plt.tight_layout()
plt.savefig(C.FIGURES / "Figure_4.pdf"); plt.savefig(C.FIGURES / "Figure_4.png", dpi=150)
