"""Step 8h - Monthly event study of the fintech-bank gap (reference month: December 2023) for recorded fraud,
fraud complaints and the records-to-complaints ratio. Entity and month effects, lagged log clients; 95% CR1 bands.
Outputs: t8_event_study.csv, Figure_A1.pdf"""
from __future__ import annotations
import sys, importlib.util, warnings
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utils as U, config as C
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent / "08b_complaints_benchmark.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
d = b.load()
ks = [k for k in sorted(d.k.unique()) if k != -1]
for k in ks: d[f"e{k}"] = ((d.k == k) & (d.fintech == 1)).astype(float)
names = [f"e{k}" for k in ks]
rows = []
for y, l in [("y_rec", "Recorded fraud"), ("y_compl", "Fraud complaints"), ("y_cap", "Records-to-complaints ratio")]:
    m = U.TWFE(d, y, names + ["ln_cust_l1"])
    for k, n in zip(ks, names):
        bb, se, _, p = m.coef(n); rows.append(dict(outcome=l, k=k, beta=bb, se=se, p=p))
    pre = [m.coef(n)[0] for k, n in zip(ks, names) if k < -1]
    rows.append(dict(outcome=l, k="pre-mean", beta=float(np.mean(pre)), se=np.nan, p=np.nan))
T = pd.DataFrame(rows); T.to_csv(C.TABLES / "t8_event_study.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=False)
for a, l in zip(ax, ["Recorded fraud", "Fraud complaints", "Records-to-complaints ratio"]):
    t = T[(T.outcome == l) & (T.k != "pre-mean")].copy(); t["k"] = t.k.astype(int)
    t = pd.concat([t, pd.DataFrame([dict(outcome=l, k=-1, beta=0.0, se=0.0)])]).sort_values("k")
    a.fill_between(t.k, t.beta - 1.96 * t.se, t.beta + 1.96 * t.se, color="#9ecae1", alpha=0.6, lw=0)
    a.plot(t.k, t.beta, "o-", color="#1f4e79", ms=3, lw=1.2); a.axhline(0, color="k", lw=0.6); a.axvline(-0.5, color="k", ls=":", lw=1)
    a.set_title(l, fontsize=10); a.set_xlabel("Months relative to January 2024", fontsize=8); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(C.FIGURES / "Figure_A1.pdf"); plt.savefig(C.FIGURES / "Figure_A1.png", dpi=150)
print(T[T.k == "pre-mean"].round(3)); print(T[(T.k != "pre-mean")].assign(k=lambda x: x.k.astype(int)).query("k>=0").groupby("outcome").beta.mean().round(3))
