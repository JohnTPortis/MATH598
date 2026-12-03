"""Build the small-area performance figure and the two-page PDF."""

from __future__ import annotations

import logging
import pathlib
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt       # noqa: E402
import numpy as np                    # noqa: E402
import pandas as pd                   # noqa: E402

from .data import OUT, ROOT           # noqa: E402

log = logging.getLogger("methodcmp.report")

DOCS = ROOT / "docs"
FIG = DOCS / "method_comparison_fig.pdf"

SHORT = {
    "Direct estimate": "Direct",
    "M0  covariates+pooling+state+similarity": "M0 (ours)",
    "M1  SSD (Kawano et al.), core": "M1 SSD core",
    "M1f SSD on M0's design": "M1f SSD full",
    "M2  BYM on M0's design": "M2 BYM full",
    "--  FH (Bayes), core": "FH core",
    "--  BYM, core": "BYM core",
    "--  Datta-Mandal, core": "DM core",
}
ORDER = ["Direct", "M0 (ours)", "M1 SSD core", "M1f SSD full", "M2 BYM full",
         "FH core", "BYM core", "DM core"]


def figure(tab: pd.DataFrame, paired: pd.DataFrame) -> None:
    """Left: RMSE by sample-size quartile. Right: paired gap against M0."""
    t = tab.copy()
    t["short"] = t.model.map(SHORT).fillna(t.model)
    quarts = ["Q1", "Q2", "Q3", "Q4"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1.25, 1]})

    cmap = plt.get_cmap("tab10")
    shown = [m for m in ORDER if m in set(t.short)]
    for i, m in enumerate(shown):
        g = t[(t.short == m) & t.subset.isin(quarts)].set_index("subset")
        if g.empty:
            continue
        ys = [g.loc[q, "rmse_vs_truth"] for q in quarts if q in g.index]
        xs = [q for q in quarts if q in g.index]
        style = dict(lw=2.4, ms=7, zorder=5) if m == "M0 (ours)" else \
            dict(lw=1.4, ms=5, alpha=0.85)
        ax1.plot(xs, ys, marker="o",
                 color="black" if m == "M0 (ours)" else cmap(i % 10),
                 label=m, **style)
    med = (t[t.subset.isin(quarts)].drop_duplicates("subset")
           .set_index("subset")["median_sample"])
    ax1.set_xticks(range(len(quarts)))
    ax1.set_xticklabels([f"{q}\nn≈{int(med.get(q, 0))}" for q in quarts])
    ax1.set_ylabel("RMSE against the truth (pp)")
    ax1.set_title("Error by area sample size", fontsize=10)
    ax1.grid(alpha=0.25, lw=0.5)
    ax1.legend(fontsize=6.5, ncol=2, frameon=False)

    p = paired[paired.subset.isin(quarts)].copy()
    p["short"] = p.model.map(SHORT).fillna(p.model)
    models = [m for m in ORDER if m in set(p.short)]
    width = 0.8 / max(len(models), 1)
    for i, m in enumerate(models):
        g = p[p.short == m].set_index("subset")
        xs = np.arange(len(quarts)) + i * width - 0.4 + width / 2
        vals = [g.loc[q, "mean_diff"] if q in g.index else np.nan
                for q in quarts]
        lo = [g.loc[q, "mean_diff"] - g.loc[q, "lo90"] if q in g.index
              else np.nan for q in quarts]
        hi = [g.loc[q, "hi90"] - g.loc[q, "mean_diff"] if q in g.index
              else np.nan for q in quarts]
        ax2.bar(xs, vals, width=width * 0.92, label=m,
                color=cmap((ORDER.index(m)) % 10), alpha=0.9)
        ax2.errorbar(xs, vals, yerr=[lo, hi], fmt="none",
                     ecolor="0.25", elinewidth=0.8, capsize=1.5)
    ax2.axhline(0, color="black", lw=1.0)
    ax2.set_xticks(range(len(quarts)))
    ax2.set_xticklabels(quarts)
    ax2.set_ylabel("MSE minus M0's (pp$^2$)")
    ax2.set_title("Paired gap against M0, 90% interval\n"
                  "below zero = better than M0", fontsize=10)
    ax2.grid(alpha=0.25, lw=0.5, axis="y")
    ax2.legend(fontsize=6.5, ncol=2, frameon=False)

    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s", FIG)


def _tex_escape(s: str) -> str:
    return (s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            .replace("#", r"\#"))


def _pdflatex() -> str:
    """pdflatex is not on PATH in every shell on this machine."""
    import shutil
    for cand in ("pdflatex", "/Library/TeX/texbin/pdflatex",
                 "/usr/local/texlive/2024/bin/universal-darwin/pdflatex"):
        found = shutil.which(cand) or (cand if pathlib.Path(cand).exists()
                                       else None)
        if found:
            return found
    raise RuntimeError("pdflatex not found")


def build_pdf(tex: str, stem: str = "method_comparison") -> None:
    path = DOCS / f"{stem}.tex"
    path.write_text(tex)
    exe = _pdflatex()
    for _ in range(2):
        r = subprocess.run(
            [exe, "-interaction=nonstopmode", "-halt-on-error",
             f"{stem}.tex"], cwd=DOCS, capture_output=True, text=True)
    if r.returncode != 0:
        tail = "\n".join(r.stdout.splitlines()[-40:])
        raise RuntimeError(f"pdflatex failed:\n{tail}")
    log.info("Wrote %s", DOCS / f"{stem}.pdf")
