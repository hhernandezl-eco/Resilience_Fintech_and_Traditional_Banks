"""Step 8i - (i) Main DiD without the lagged log-clients control; number of entity-month observations.
(ii) Relative-magnitude check in the spirit of Rambachan and Roth (2023): size of the January 2024 jump in the
event study relative to the largest month-to-month change in the pre-period.
Outputs: t8_nocontrol.csv, t8_relmag.csv"""
from __future__ import annotations
import sys, importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utils as U, config as C
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent / "08b_complaints_benchmark.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
d = U.did_design(b.load())
rows = []
for y, l in [("y_rec", "Recorded fraud"), ("y_compl", "Fraud complaints"), ("y_cap", "RCR")]:
    m = U.TWFE(d, y, ["did"]); bb, se, _, p = m.coef("did"); _, _, pp = U.permutation_did(d, y, [], B=10000)
    rows.append(dict(outcome=l, beta=bb, se=se, p_wcr=m.wcr_pvalue("did", B=2999), p_perm=pp, n_obs=m.n, n_ent=m.ne))
T = pd.DataFrame(rows); T.to_csv(C.TABLES / "t8_nocontrol.csv", index=False); print(T.round(3).to_string())
es = pd.read_csv(C.TABLES / "t8_event_study.csv"); es = es[es.k != "pre-mean"].copy(); es["k"] = es.k.astype(int)
out = []
for l, g in es.groupby("outcome"):
    g = pd.concat([g, pd.DataFrame([dict(outcome=l, k=-1, beta=0.0)])]).sort_values("k").set_index("k").beta
    pre = g.loc[:-1]; jump = g.loc[0] - g.loc[-1]; maxpre = pre.diff().abs().max()
    out.append(dict(outcome=l, jump_k0=jump, max_pre_monthly_change=maxpre, ratio=abs(jump) / maxpre))
R = pd.DataFrame(out); R.to_csv(C.TABLES / "t8_relmag.csv", index=False); print(R.round(3))
