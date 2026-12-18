"""Step 8f - Mechanism: licence class versus time inside the supervisory perimeter versus technology.
Supervisory entry = first month an entity appears in SFC reporting (2006 onward; left-censored for older banks).
Outputs: t8_mech_entity.csv (entity-level Jan-2024 steps), t8_mech_panel.csv, t8_mech_lulo.csv"""
from __future__ import annotations
import sys, importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utils as U, config as C
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent / "08b_complaints_benchmark.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
d = b.load()
fa = pd.read_csv(C.DATA_PROC / "supervisory_entry.csv")[["entity_id", "age_m_jan24"]]
d = d.merge(fa, on="entity_id", how="left"); d["ln_age"] = np.log(d.age_m_jan24); d["young"] = (d.age_m_jan24 < 72).astype(int)
d["ln_rec"] = np.log1p(d.fraud); d["ln_compl"] = np.log1p(d.compl_fraudlike)
# entity-level steps (Jan-Jun 2024 vs Jul-Dec 2023)
w = d[(d.k >= -6) & (d.k < 6)].copy(); w["po"] = w.k >= 0
e = w.groupby(["entity_id", "entity", "fintech", "age_m_jan24", "po"])[["ln_rec", "ln_compl", "y_cap"]].mean().unstack("po")
st = pd.DataFrame({"d_rec": e["ln_rec"][True] - e["ln_rec"][False], "d_compl": e["ln_compl"][True] - e["ln_compl"][False],
                   "d_rcr": e["y_cap"][True] - e["y_cap"][False]}).reset_index()
st.to_csv(C.TABLES / "t8_mech_entity.csv", index=False)
X = sm.add_constant(pd.DataFrame({"SEDPE": st.fintech, "ln_age": np.log(st.age_m_jan24)}))
rows = []
for v in ["d_rec", "d_rcr"]:
    m = sm.OLS(st[v], X).fit(cov_type="HC1")
    rows.append(dict(model="cross-section entity step", outcome=v, b_sedpe=m.params["SEDPE"], se_sedpe=m.bse["SEDPE"], p_sedpe=m.pvalues["SEDPE"],
                     b_lnage=m.params["ln_age"], se_lnage=m.bse["ln_age"], p_lnage=m.pvalues["ln_age"], n=len(st)))
# panel DiD with both interactions
dd = U.did_design(d); dd["post_young"] = dd.post * dd.young
for y in ["y_rec", "y_cap", "y_compl"]:
    m = U.TWFE(dd, y, ["did", "post_young", "ln_cust_l1"]); a = m.coef("did"); g = m.coef("post_young")
    rows.append(dict(model="panel: Fintech x Post + Young x Post", outcome=y, b_sedpe=a[0], se_sedpe=a[1], p_sedpe=a[3],
                     b_young=g[0], se_young=g[1], p_young=g[3], p_wcr_sedpe=m.wcr_pvalue("did", B=2999), n=m.ne))
T = pd.DataFrame(rows); T.to_csv(C.TABLES / "t8_mech_panel.csv", index=False); print(T.round(3).to_string())
# Lulo Bank (digital bank) as the 'treated' unit among banks: randomization rank over banks
bk = d[d.fintech == 0].copy(); out = []
for y in ["y_rec", "y_cap"]:
    betas = {}
    for eid in bk.entity_id.unique():
        s = bk.copy(); s["fintech"] = (s.entity_id == eid).astype(int); s = U.did_design(s)
        betas[eid] = U.TWFE(s, y, ["did", "ln_cust_l1"]).coef("did")[0]
    bl = betas["1_65"]; ser = pd.Series(betas)
    out.append(dict(outcome=y, lulo_beta=bl, rank_p=(np.sum(np.abs(ser) >= abs(bl))) / len(ser), median_bank_beta=ser.median()))
L = pd.DataFrame(out); L.to_csv(C.TABLES / "t8_mech_lulo.csv", index=False); print(L.round(3))
