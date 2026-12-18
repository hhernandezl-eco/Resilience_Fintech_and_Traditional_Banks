"""Step 8a - Build the entity-month panel of customer complaints filed with the SFC (2023-2024).

Source: SFC consumer-complaint microdata (one row per complaint: entity, product, motive, channel,
date, receiving instance). Raw files are large and are not distributed; place them in data/raw/
(SS2023_unido (1).txt, tab-separated; SS2024_.txt, comma-separated) or set COMPLAINTS_DIR.
Output: data/processed/complaints_panel_2023_2024.csv (skipped if raw files are absent).

Fraud-related motives (SFC macro-motives): unrecognised transaction, alleged impersonation,
channel security, unauthorised onboarding. 'ext' = lodged with the SFC or the financial-consumer
ombudsman (DCF) instead of with the supervised entity.
"""
from __future__ import annotations
import os, sys, unicodedata
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

RAW = Path(os.environ.get("COMPLAINTS_DIR", C.DATA_RAW))
OUT = C.DATA_PROC / "complaints_panel_2023_2024.csv"

def norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()

def main():
    f23, f24 = RAW / "SS2023_unido (1).txt", RAW / "SS2024_.txt"
    if not (f23.exists() and f24.exists()):
        print("[skip] raw complaint files not found; using processed complaints panel"); return
    d23 = pd.read_csv(f23, sep="\t", dtype=str, usecols=range(11), low_memory=False)
    d23.columns = ["fecha", "instancia", "key", "tipo_ent", "entidad", "producto", "motivo", "depto", "mpio", "canal", "digital"]
    d23["fecha"] = pd.to_datetime(d23.fecha, errors="coerce", format="mixed")
    d23["entity_id"] = d23.key.str.replace("-", "_", regex=False)
    d24 = pd.read_csv(f24, dtype=str, low_memory=False)
    d24["fecha"] = pd.to_datetime(d24.fecha_creacion, errors="coerce")
    d24["entity_id"] = d24.tipo_entidad.str.strip() + "_" + d24.codigo_entidad.str.strip()
    d24 = d24.rename(columns={"nombre_macro_motivo": "motivo", "insta_recepcion": "instancia"})
    cols = ["fecha", "entity_id", "motivo", "instancia"]
    d = pd.concat([d23[cols], d24[cols]], ignore_index=True).dropna(subset=["fecha"])
    d = d[d.entity_id.str.match(r"^(1|128)_")]
    m = d.motivo.fillna("").map(norm)
    d["ym"] = d.fecha.dt.year * 100 + d.fecha.dt.month
    d["unrec"] = m.str.contains("no reconocida")
    d["imperson"] = m.str.contains("suplantacion")
    d["secchan"] = m.str.contains("seguridad en canales")
    d["unauth"] = m.str.contains("vinculacion no autorizada")
    d["fraudlike"] = d.unrec | d.imperson | d.secchan | d.unauth
    ins = d.instancia.fillna("").map(norm)
    d["ext"] = ins.str.contains("superintendencia|defensor")
    d["all"] = True
    d["fraudlike_ext"] = d.fraudlike & d.ext
    g = d.groupby(["entity_id", "ym"]).agg(
        compl_all=("all", "sum"), compl_unrec=("unrec", "sum"), compl_imperson=("imperson", "sum"),
        compl_secchan=("secchan", "sum"), compl_unauth=("unauth", "sum"),
        compl_fraudlike=("fraudlike", "sum"), compl_fraudlike_ext=("fraudlike_ext", "sum")).reset_index()
    C.DATA_PROC.mkdir(parents=True, exist_ok=True)
    g.to_csv(OUT, index=False); print("wrote", OUT, g.shape)

if __name__ == "__main__":
    main()
