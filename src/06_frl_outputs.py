"""Step 6 - Manuscript layout: combined Figure 1, master DiD + mechanism
table, merged descriptive table, trimmed robustness table and appendix figures.

Reads the raw CSVs written by steps 2-5, so run those first.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils as U  # noqa: E402
import config as C  # noqa: E402
import figs as F  # noqa: E402

plt.rcParams.update(F.RC)
T = C.TABLES
ACTIVE = {"128_3", "128_5"}


def wrap(body: str, caption: str, label: str, notes: str, font: str = "\\small") -> str:
    return "\n".join(["\\begin{table}[!htbp]\\centering", font, f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                      "\\resizebox{\\textwidth}{!}{%", body.strip(), "}",
                      f"\\par\\vspace{{2pt}}\\parbox{{\\textwidth}}{{\\footnotesize {notes}}}", "\\end{table}"])


def star(p):
    return U.stars(p) if p == p else ""


# --------------------------------------------------------------------------- PPML permutation
def _ppml_fit(d, y):
    import statsmodels.api as sm
    tot = d.groupby("entity_id")[y].transform("sum")
    d = d[tot > 0]
    X = pd.concat([d[["did"]], pd.get_dummies(d.entity_id, drop_first=True, dtype=float),
                   pd.get_dummies(d.ym, drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X)
    return sm.GLM(d[y], X, family=sm.families.Poisson(), offset=np.log(d.customers)).fit().params["did"]


def ppml_permutation(B: int = 2000) -> None:
    """Randomization inference for the PPML DiD (CR1 errors are unreliable with <=5 treated clusters)."""
    import warnings
    warnings.filterwarnings("ignore")
    df = U.load_panel()
    ents = df.entity_id.unique()
    nf = int(df[df.fintech == 1].entity_id.nunique())
    rows = []
    for y, lab in [("fraud", "total"), ("fraud_liab", "deposit")]:
        rng = np.random.default_rng(C.SEED)
        d = df.copy()
        d["did"] = d.fintech * d.post
        obs = _ppml_fit(d, y)
        dr = []
        for _ in range(B):
            f = set(rng.choice(ents, nf, replace=False))
            d["did"] = d.entity_id.isin(f).astype(float) * d.post
            try:
                dr.append(_ppml_fit(d, y))
            except Exception:
                pass
        dr = np.array(dr)
        rows.append(dict(outcome=lab, beta=obs, draws=len(dr), p_perm=(1 + np.sum(np.abs(dr) >= abs(obs))) / (len(dr) + 1)))
    pd.DataFrame(rows).to_csv(T / "ppml_perm_raw.csv", index=False)
    print(pd.DataFrame(rows))


# --------------------------------------------------------------------------- figures
def figures():
    full = U.load_raw_panel()
    es_all = pd.read_csv(T / "eventstudy_all_raw.csv")
    es_act = pd.read_csv(T / "eventstudy_active_raw.csv")
    # Figure 1 (main text): (a) aggregate series, (b) event study, five SEDPEs
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    F.plot_agg_series(axes[0], full)
    F.plot_event_study(axes[1], es_all, "(b) Event study, five SEDPEs")
    fig.tight_layout()
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / "fig1_combined.pdf")
    fig.savefig(C.FIGURES / "fig1_combined.eps")
    fig.savefig(C.FIGURES / "fig1_combined.png", dpi=600)
    plt.close(fig)

    # Figure A.2: (a) event study active fintechs, (b) group means incl. silent fintechs
    df = U.load_panel()
    f = df.copy()
    f["grp"] = np.where(f.group == "Fintech", np.where(f.entity_id.isin(ACTIVE), "Active fintechs", "Silent fintechs"), "Banks")
    g = f.groupby(["grp", "date"]).y.mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    F.plot_event_study(axes[0], es_act, "(a) Event study, active fintechs")
    for k, c in [("Banks", "#1F3A5F"), ("Active fintechs", "#C2410C"), ("Silent fintechs", "#D9A441")]:
        s = g[g.grp == k]
        axes[1].plot(s.date, s.y, color=c, lw=1.4, label=k)
    axes[1].axvline(pd.Timestamp("2024-01-01"), color="grey", ls="--", lw=.8)
    axes[1].set_ylabel("Mean ln(1 + fraud per 100k clients)")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
    axes[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.34))
    axes[1].set_title("(b) Mean outcome by subgroup", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "figA2_active_and_subgroups.pdf")
    fig.savefig(C.FIGURES / "figA2_active_and_subgroups.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- tables
def master_table():
    R = pd.read_csv(T / "tab4_did_raw.csv")
    P = pd.read_csv(T / "ppml_deposit_raw.csv").iloc[0]
    Rb = pd.read_csv(T / "tab8_robustness_raw.csv")
    dep = Rb[Rb.Variant.str.startswith("Deposit-side fraud only")].reset_index(drop=True)
    dyn = pd.read_csv(T / "tab_dynamics_raw.csv")
    pp = pd.read_csv(T / "ppml_perm_raw.csv").set_index("outcome").p_perm
    cols = []
    for i in range(5):
        r = R.iloc[i]
        cols.append(dict(b=r.beta, se=r.se, pc=r.p_cr1, pw=r.p_wcr, pp=r.p_perm, n=int(r.n_ent), nf=int(r.n_fin),
                         st=r.p_perm, est="OLS-FE", ctl="Yes" if i else "No"))
    r = R.iloc[5]
    cols.append(dict(b=r.beta, se=r.se, pc=r.p_cr1, pw=np.nan, pp=pp["total"], n=int(r.n_ent), nf=int(r.n_fin),
                     st=pp["total"], est="PPML", ctl="Exposure"))
    for i in range(2):
        r = dep.iloc[i]
        cols.append(dict(b=r.beta, se=r.se, pc=r.p_cr1, pw=r.p_wcr, pp=r.p_perm, n=int(r.entities), nf=int(r.fintechs),
                         st=r.p_perm, est="OLS-FE", ctl="Yes"))
    cols.append(dict(b=P.beta, se=P.se, pc=P.p_cr1, pw=np.nan, pp=pp["deposit"], n=int(P.n_ent), nf=int(P.n_fin),
                     st=pp["deposit"], est="PPML", ctl="Exposure"))
    samp = ["All", "All", "vs MFI", "vs large", "Active", "All", "All", "Active", "All"]

    def num(x):
        return "" if x != x else f"{x:.3f}"

    rows = [
        ("Fintech $\\times$ Post", [f"{c['b']:.3f}{star(c['st'])}" for c in cols]),
        ("(CR1 s.e.)", [f"({c['se']:.3f})" for c in cols]),
        ("$p$ (CR1)", [num(c["pc"]) for c in cols]),
        ("$p$ (WCR)", [num(c["pw"]) for c in cols]),
        ("$p$ (perm.)", [num(c["pp"]) for c in cols]),
        ("\\midrule Estimator", [c["est"] for c in cols]),
        ("Lagged ln clients / exposure", [c["ctl"] for c in cols]),
        ("Fintech sample", samp),
        ("Entities", [str(c["n"]) for c in cols]),
        ("Fintechs", [str(c["nf"]) for c in cols]),
    ]
    head1 = "& \\multicolumn{6}{c}{Total fraud (absorption)} & \\multicolumn{3}{c}{Deposit-and-payment side only (like-for-like)} \\\\"
    cm = "\\cmidrule(lr){2-7}\\cmidrule(lr){8-10}"
    head2 = " & " + " & ".join(f"({i})" for i in range(1, 10)) + " \\\\"
    body = ["\\begin{tabular}{l" + "c" * 9 + "}", "\\toprule", head1, cm, head2, "\\midrule"]
    for lab, v in rows:
        body.append(f"{lab} & " + " & ".join(v) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}"]
    d = dyn.set_index("term")
    sl, pt = d.iloc[1], d.iloc[2]
    notes = (
        "Dependent variable: ln(1 + fraud events per 100,000 retail clients) in OLS-FE columns; monthly fraud event counts "
        "with log clients as exposure in PPML columns (semi-elasticities; entities with no events are dropped by the entity "
        "effects). Columns (1)--(6) use total reported fraud; columns (7)--(9) use only deposit-and-payment-side events, the "
        "product perimeter shared by SEDPEs and banks. All models include entity and month fixed effects; Post = 2024m1 onward; "
        "MFI = microfinance banks. Stars follow the permutation $p$-value in all columns; in PPML columns the CR1 standard errors are shown for completeness but are unreliable with so few treated clusters (3 fintechs have deposit-side events), and the permutation $p$-value (2,000 draws) is the relevant one. WCR: wild cluster "
        "bootstrap-$t$, Webb weights, null imposed (4,999 draws); permutation: 20,000 re-assignments of the fintech label. "
        f"Pre-trend and recovery tests (specification 2 with additional terms): Fintech $\\times$ pre-period linear trend "
        f"{pt.beta:.3f} (CR1 s.e.\\ {pt.se:.3f}; $p_{{CR1}}={pt.p_cr1:.2f}$; $p_{{WCR}}={pt.p_wcr:.2f}$); Fintech $\\times$ Post $\\times$ months since "
        f"shock (recovery slope) {sl.beta:.3f} ($p_{{CR1}}={sl.p_cr1:.2f}$; $p_{{WCR}}={sl.p_wcr:.2f}$)."
    )
    (T / "tab_master_did.tex").write_text(wrap("\n".join(body),
        "Absorption of the January-2024 escalation and deposit-side mechanism: difference-in-differences estimates",
        "tab:did", notes, "\\footnotesize"), encoding="utf-8")


def descriptives_table():
    t2 = pd.read_csv(T / "tab2_descriptives.csv", dtype=str)
    comp = pd.read_csv(T / "tab7_composition_raw.csv").set_index("Group")
    body = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
            "& \\multicolumn{2}{c}{Fintechs} & \\multicolumn{2}{c}{Banks} & & \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
            "Variable & Mean & Median & Mean & Median & Diff. & $p$ (perm.) \\\\", "\\midrule",
            "\\multicolumn{7}{l}{\\textit{Panel A. Entity-level descriptives (2023m1--2024m12)}} \\\\"]
    for _, r in t2.iterrows():
        body.append(f"{r['Variable']} & {r['Fintech mean']} & {r['Fintech median']} & {r['Bank mean']} & "
                    f"{r['Bank median']} & {r['Diff. in means']} & {r['Perm. p-value']} \\\\")
    body.append("\\midrule")
    body.append("\\multicolumn{7}{l}{\\textit{Panel B. Product-side composition of fraud (pooled events)}} \\\\")
    F_, B_ = comp.loc["Fintech"], comp.loc["Bank"]
    items = [("Fraud events (total)", "Fraud events", "{:,.0f}"),
             ("Deposit/payment side (\\%)", "Deposit/payment side (%)", "{:.1f}"),
             ("Credit side (\\%)", "Credit side (%)", "{:.1f}"),
             ("Unrecognised-transaction claims per fraud event", "Unrecognised-transaction claims per fraud event", "{:.2f}"),
             ("Misconduct claims per fraud event", "Misconduct claims per fraud event", "{:.2f}")]
    for lab, key, fm in items:
        body.append(f"{lab} & {fm.format(F_[key])} & -- & {fm.format(B_[key])} & -- & -- & -- \\\\")
    body += ["\\bottomrule", "\\end{tabular}"]
    notes = ("Panel A: entity-level averages; 5 fintechs and 25 banks (21 banks for digital-channel transactions); $p$ is the "
             "randomization-inference $p$-value for the difference in means (10,000 re-assignments of the fintech label). "
             "Panel B: pooled event counts; SEDPEs are licensed for deposits and payments only, so credit-side fraud is structurally "
             "absent for them. Unrecognised-transaction and misconduct claims are separate SFC categories not included in fraud counts.")
    (T / "tab_t1_descriptives.tex").write_text(wrap("\n".join(body),
        "Descriptive statistics and product-side composition of reported fraud", "tab:desc", notes), encoding="utf-8")


def robustness_table():
    R = pd.read_csv(T / "tab8_robustness_raw.csv")
    R = R[~R.Variant.str.startswith("Deposit-side")].reset_index(drop=True)
    body = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
            "Variant & Fintech $\\times$ Post & (CR1 s.e.) & $p$ (CR1) & $p$ (WCR) & $p$ (perm.) & Entities & Fintechs \\\\",
            "\\midrule"]
    loo_done = False
    for _, r in R.iterrows():
        v = r.Variant.replace(">=", "$\\geq$").replace("%", "\\%")
        if v.startswith("Leave out") and not loo_done:
            body.append("\\midrule")
            loo_done = True
        body.append(f"{v} & {r.beta:.3f}{U.stars(r.p_perm)} & ({r.se:.3f}) & {r.p_cr1:.3f} & {r.p_wcr:.3f} & "
                    f"{r.p_perm:.3f} & {int(r.entities)} & {int(r.fintechs)} \\\\")
    body += ["\\bottomrule", "\\end{tabular}"]
    notes = ("Each row re-estimates the baseline DiD (entity and month fixed effects, lagged ln clients) under the indicated "
             "change. Stars follow the permutation $p$-value (1,999 WCR draws; 5,000 permutations). The Jul-2023 placebo uses 2023 only. "
             "The deposit-side (like-for-like) specifications are reported in Table~\\ref{tab:did}, columns (7)--(9).")
    (T / "tab_t4_robustness.tex").write_text(wrap("\n".join(body),
        "Robustness and leave-one-fintech-out", "tab:rob", notes), encoding="utf-8")


if __name__ == "__main__":
    if not (T / "ppml_perm_raw.csv").exists() or "--force" in sys.argv:
        ppml_permutation()
    figures()
    master_table()
    descriptives_table()
    robustness_table()
    print("Layout outputs written.")
