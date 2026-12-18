"""Step 8g - (i) Intensive-margin RCR without the +1: PPML of records with offset ln(complaints), on entity-months
with positive complaints. (ii) Why PPML with transaction exposure differs from OLS for complaints: growth of
transactions, complaints and records at Aval versus banks; PPML excluding Aval.
Outputs: t8_rcr_ppml.csv, t8_tx_decomp.csv"""
from __future__ import annotations
import sys, importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
warnings.filterwarnings("ignore")
import statsmodels.api as sm
spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent / "08b_complaints_benchmark.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
d = b.load()

def ppml(df, ycol, exposure, B=1000):
    """PPML DiD with entity and month effects, offset ln(exposure); cluster-robust s.e. and randomization p."""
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
pos = d[d.compl_fraudlike > 0].copy()
r = ppml(pos, "fraud", "compl_fraudlike", B=1000); r.update(spec="PPML records, offset ln(fraud complaints), complaints>0"); rows.append(r)
pos2 = pos[pos.entity_id != "128_3"]
r = ppml(pos2, "fraud", "compl_fraudlike", B=1000); r.update(spec="same, excluding Aval"); rows.append(r)
dt = d[d.digital_txn > 0].copy()
r = ppml(dt[dt.entity_id != "128_3"], "compl_fraudlike", "digital_txn", B=1000); r.update(spec="PPML complaints, offset ln(transactions), excluding Aval"); rows.append(r)
r = ppml(dt[dt.entity_id != "128_3"], "fraud", "digital_txn", B=1000); r.update(spec="PPML records, offset ln(transactions), excluding Aval"); rows.append(r)
T = pd.DataFrame(rows); T.to_csv(C.TABLES / "t8_rcr_ppml.csv", index=False); print(T.round(3).to_string())
# growth decomposition: Jan-Jun 2024 vs Jul-Dec 2023
w = d[(d.k >= -6) & (d.k < 6)].copy(); w["po"] = np.where(w.k >= 0, "post", "pre")
w["unit"] = np.where(w.entity_id == "128_3", "Aval", np.where(w.fintech == 1, "Other fintechs", "Banks"))
g = w.groupby(["unit", "po"])[["digital_txn", "compl_fraudlike", "fraud", "customers"]].sum().unstack("po")
out = pd.DataFrame({v + "_growth": g[v]["post"] / g[v]["pre"] for v in ["digital_txn", "compl_fraudlike", "fraud", "customers"]})
out.to_csv(C.TABLES / "t8_tx_decomp.csv"); print(out.round(2))
