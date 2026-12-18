"""Step 8d - What is the January 2024 step? Tests of four alternative explanations.
(i) genuine fraud surge -> complaints (see 08b); (ii) bank-specific events -> simultaneity across banks;
(iii) fraud-specific reclassification -> same step in non-fraud categories of the same report + fintech placebo;
(iv) local shocks (e.g. turnover of mayors/governors on 1 Jan 2024) -> department-level complaints.
Outputs: t8_step_form.csv, t8_placebo_form.csv, t8_simultaneity.csv, t8_departments.csv"""
from __future__ import annotations
import sys, unicodedata, importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import config as C
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent / "08b_complaints_benchmark.py"); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
d = b.load()
d["y_misc"] = np.log1p(d.misconduct / d.customers * 1e5); d["y_unr"] = np.log1p(d.unrecognised / d.customers * 1e5)
d["ln_misc"] = np.log1p(d.misconduct); d["ln_unr"] = np.log1p(d.unrecognised); d["ln_rec"] = np.log1p(d.fraud)
rows = [b.step(d, "ln_rec", "Fraud records", "Bank", 6), b.step(d, "ln_misc", "Bad-practice claims (records)", "Bank", 6), b.step(d, "ln_unr", "Unrecognised-claim records", "Bank", 6)]
pd.DataFrame(rows).to_csv(C.TABLES / "t8_step_form.csv", index=False)
pl = [b.did(d, "y_misc", "Bad-practice records, DiD"), b.did(d, "y_unr", "Unrecognised-claim records, DiD")]
pd.DataFrame(pl).to_csv(C.TABLES / "t8_placebo_form.csv", index=False)
w = d[(d.group == "Bank") & d.ym.isin([202312, 202401])].pivot_table(index="entity", columns="ym", values="fraud")
w = w[w[202312] > 0]; r = w[202401] / w[202312]
pd.DataFrame(dict(n_banks=[len(r)], share_gt_1_5=[(r > 1.5).mean()], median_ratio=[r.median()])).to_csv(C.TABLES / "t8_simultaneity.csv", index=False)
raw = C.DATA_RAW
if (raw / "SS2024_.txt").exists():
    n = lambda s: s.fillna("").map(lambda x: unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().lower())
    a = pd.read_csv(raw / "SS2023_unido (1).txt", sep="\t", dtype=str, usecols=[0, 3, 6, 7]); a.columns = ["f", "t", "m", "dep"]
    a["f"] = pd.to_datetime(a.f, errors="coerce", format="mixed"); a = a[(a.f.dt.month == 12) & a.t.fillna("").str.contains("BANCARIOS|DEP")]
    bb = pd.read_csv(raw / "SS2024_.txt", dtype=str, usecols=["tipo_entidad", "departamento", "nombre_macro_motivo", "fecha_creacion"]); bb.columns = ["t", "dep", "m", "f"]
    bb["f"] = pd.to_datetime(bb.f, errors="coerce"); bb = bb[(bb.f.dt.month == 1) & bb.t.isin(["1", "128"])]
    fl = lambda df: n(df.m).str.contains("no reconocida|suplantacion|seguridad en canales|no autorizada")
    for df in (a, bb): df["dep"] = n(df.dep).str.replace("bogota, d.c.", "bogota d.c.")
    x = pd.concat([a[fl(a)].groupby("dep").size(), bb[fl(bb)].groupby("dep").size()], axis=1, keys=["dec2023", "jan2024"]).dropna()
    x = x[x.dec2023 >= 300]; x["ratio"] = x.jan2024 / x.dec2023; x.to_csv(C.TABLES / "t8_departments.csv"); print(x.ratio.describe())
print(pd.DataFrame(rows).round(3)); print(pd.DataFrame(pl).round(3)); print(r.describe())
