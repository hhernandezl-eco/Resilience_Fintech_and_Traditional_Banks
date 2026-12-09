"""Reusable plotting helpers shared by the figure scripts."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RC = {"font.family": "serif", "font.size": 9, "axes.spines.top": False,
      "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"}
COL = {"Fintech": "#C2410C", "Bank": "#1F3A5F", "Microfinance bank": "#2E8B57",
       "Large bank": "#1F3A5F", "Fintech (SEDPE)": "#C2410C", "Other bank": "#7A8BA3",
       "Digital bank": "#B8860B"}


def plot_agg_series(ax, full: pd.DataFrame, title: str = "(a) Aggregate fraud intensity, 2019-2024",
                    labels: bool = True) -> None:
    """Aggregate monthly fraud intensity by group with the two regime markers.

    The two vertical-line labels are rotated 90 degrees and anchored on the
    outer side of each line (Jan-23 to the left, Jan-24 to the right) so they
    can never overlap, whatever the figure width.
    """
    f = full[(full.customers > 0) & (full.no_retail_base == 0)].copy()
    f["grp2"] = np.where(f.group == "Fintech", "Fintech (SEDPE)",
                         np.where(f.entity_type == "Microfinance bank", "Microfinance banks",
                                  "Other banks"))
    g = f.groupby(["grp2", "date"]).agg(fr=("fraud", "sum"), cu=("customers", "sum")).reset_index()
    g["rate"] = g.fr / g.cu * 1e5
    colors = {"Fintech (SEDPE)": COL["Fintech"], "Microfinance banks": COL["Microfinance bank"],
              "Other banks": COL["Bank"]}
    for k, s in g.groupby("grp2"):
        s = s.sort_values("date")
        ax.plot(s.date, s.rate.clip(lower=0.003), color=colors[k], lw=1.3, label=k)
    ax.set_yscale("log")
    ax.set_ylim(0.002, 400)
    d23, d24 = pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")
    ax.axvline(d23, color="grey", ls=":", lw=.9)
    ax.axvline(d24, color="grey", ls="--", lw=.9)
    # vertical labels, to the RIGHT of each line in the empty bottom band
    # (below every series after 2023), so they overlap neither each other nor data
    kw = dict(fontsize=6, color="dimgrey", va="bottom", ha="left", rotation=90,
              bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=.9))
    if labels:
        ax.text(d23 + pd.Timedelta(days=12), 0.0032, "Jan-23: new taxonomy", **kw)
        ax.text(d24 + pd.Timedelta(days=12), 0.0032, "Jan-24: escalation", **kw)
    ax.set_ylabel("Reported fraud events\nper 100,000 clients (log)")
    ax.set_title(title, fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper left")


def plot_event_study(ax, es: pd.DataFrame, title: str, ylabel: bool = True) -> None:
    ax.axhline(0, color="grey", lw=.8)
    ax.axvline(-.5, color="grey", ls="--", lw=.8)
    ax.fill_between(es.k, es.lo, es.hi, color="#F2C6B0", alpha=.6, lw=0)
    ax.plot(es.k, es.b, color="#C2410C", lw=1.3, marker="o", ms=3)
    ax.set_xlabel("Months relative to Jan-2024")
    ax.set_title(title, fontsize=9, loc="left")
    if ylabel:
        ax.set_ylabel("Fintech minus bank gap\nin ln(1 + fraud per 100k clients)")
