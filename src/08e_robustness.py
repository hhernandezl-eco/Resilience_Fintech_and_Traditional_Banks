"""Step 8e - Robustness: scale dependence of ln(1+x) (Chen & Roth 2024), PPML with exposure offsets and
cluster-robust s.e., leave-one-fintech-out, differential linear trends, transaction exposure (corrected).
Outputs: t8_rob_scale.csv, t8_rob_ppml.csv, t8_rob_loo.csv, t8_rob_trend.csv"""
from __future__ import annotations
import sys, warnings, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utils as U, config as C
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent / "08b_complaints_benchmark.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
d = b.load(); BP = 3000
# (1) scale dependence: y = ln(1 + c * events / clients)
rows = []
for c in [1e3, 1e5, 1e7]:
    for v, l in [("fraud", "Recorded fraud"), ("compl_fraudlike", "Fraud complaints")]:
        d["_y"] = np.log1p(c * d[v] / d.customers); r = b.did(d, "_y", l); r["scale_c"] = c; rows.append(r)
    for v, l in [("fraud", "Recorded fraud"), ("compl_fraudlike", "Fraud complaints")]:
        d["_y"] = np.log1p(c * d[v] / d.customers); 
dt = d[d.digital_txn > 0].copy()
for c in [1e4, 1e6, 1e8]:
    for v, l in [("fraud", "Recorded fraud per transaction"), ("compl_fraudlike", "Fraud complaints per transaction")]:
        dt["_y"] = np.log1p(c * dt[v] / dt.digital_txn); r = b.did(dt, "_y", l); r["scale_c"] = c; rows.append(r)
pd.DataFrame(rows).to_csv(C.TABLES / "t8_rob_scale.csv", index=False); print(pd.DataFrame(rows)[["outcome", "scale_c", "beta", "se", "p_wcr", "p_perm", "n_fin"]].round(3).to_string())
# (2) PPML with offsets and cluster-robust s.e.; randomization p
def ppml(df, ycol, exposure, B=BP):
    s = df[df.groupby("entity_id")[ycol].transform("sum") > 0].copy()
    ids = s.entity_id.to_numpy(); post = s.post.to_numpy(float); y = s[ycol].to_numpy(float); off = np.log(s[exposure].to_numpy(float))
    fe = pd.concat([pd.get_dummies(s.entity_id, drop_first=True, dtype=float), pd.get_dummies(s.ym, drop_first=True, dtype=float, prefix="m")], axis=1).to_numpy()
    X = np.column_stack([np.ones(len(s)), np.zeros(len(s)), fe])
    def fit(flag, cluster=False):
        X[:, 1] = np.isin(ids, list(flag)) * post
        m = sm.GLM(y, X, family=sm.families.Poisson(), offset=off)
        return m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(ids)[0]}) if cluster else m.fit()
    tr = set(s[s.fintech == 1].entity_id); f = fit(tr, True); obs = f.params[1]
    rng = np.random.default_rng(C.SEED); allids = np.unique(ids); dr = []
    for _ in range(B):
        try: dr.append(fit(set(rng.choice(allids, len(tr), replace=False))).params[1])
        except Exception: pass
    dr = np.array(dr)
    return dict(beta=obs, se=f.bse[1], p_cluster=f.pvalues[1], p_perm=(1 + np.sum(np.abs(dr) >= abs(obs))) / (len(dr) + 1), n_ent=s.entity_id.nunique(), n_fin=len(tr))
rows = []
for yc, yl in [("fraud", "Recorded fraud"), ("compl_fraudlike", "Fraud complaints")]:
    r = ppml(d, yc, "customers"); r.update(outcome=yl, exposure="clients"); rows.append(r)
    r = ppml(dt, yc, "digital_txn"); r.update(outcome=yl, exposure="digital transactions"); rows.append(r)
pd.DataFrame(rows).to_csv(C.TABLES / "t8_rob_ppml.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
# (3) leave-one-fintech-out
rows = []
for eid in d[d.fintech == 1].entity_id.unique():
    s = d[d.entity_id != eid]
    for y, l in [("y_rec", "Recorded fraud"), ("y_compl", "Fraud complaints"), ("y_cap", "RCR")]:
        r = b.did(s, y, l); r["dropped"] = d[d.entity_id == eid].entity.iloc[0]; rows.append(r)
pd.DataFrame(rows).to_csv(C.TABLES / "t8_rob_loo.csv", index=False); print(pd.DataFrame(rows)[["dropped", "outcome", "beta", "p_wcr", "p_perm"]].round(3).to_string())
# (4) differential linear trend: add Fintech x month
rows = []
d["ftrend"] = d.fintech * d.k.astype(float)
for y, l in [("y_rec", "Recorded fraud"), ("y_compl", "Fraud complaints"), ("y_cap", "RCR")]:
    dd = U.did_design(d); m = U.TWFE(dd, y, ["did", "ftrend", "ln_cust_l1"]); bb, se, _, p = m.coef("did")
    rows.append(dict(outcome=l, beta_did=bb, se=se, p_cr1=p, p_wcr=m.wcr_pvalue("did", B=2999), trend=m.coef("ftrend")[0]))
pd.DataFrame(rows).to_csv(C.TABLES / "t8_rob_trend.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
