"""Do the two scores agree on the ranking of the real models, on real data?

Part A's verdict is simulation-based. This asks the same question of the actual
Part B fits, where the truth is unknown and so neither score can be checked for
bias -- only for whether they would lead to the same decision.

One algebraic point governs the reading. Our score is the naive score minus
`k * mean(psi)`, a quantity that does not depend on the model. Subtracting a
model-independent constant cannot change a *difference* between two models, so
**our score and the naive score induce exactly the same ranking, always.** The
`-psi` term buys an interpretable level -- an RMSE against the truth rather
than against a noisy target -- not a different ordering.

So the only score here that can reorder models is Dong & Li's, through its
model-specific `2 c_hat`. That is what this compares.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

from . import scores
from .partb import per_area_errors

log = logging.getLogger("methodcmp.agreement")


def table(ctx: dict) -> pd.DataFrame:
    """Each model's score under both procedures, with its rank."""
    yA, yB = ctx["yA"], ctx["yB"]
    rows = []
    for name, fit in ctx["results"].items():
        mA, mB = fit["fB"]["pred"], fit["fA"]["pred"]
        dl = scores.dongli_score_k2(yA, yB, mA, mB)
        e = per_area_errors(fit, ctx)
        rows.append({
            "model": name,
            "ours": float(np.mean(e["err"])),
            "naive": float(np.mean(dl["naive"])),
            "dongli": float(np.mean(dl["adjusted"])),
            "mean_v": float(np.mean(dl["v"])),
            "mean_2c": float(2 * np.mean(dl["c"])),
        })
    df = pd.DataFrame(rows)
    for c in ("ours", "naive", "dongli"):
        df[f"rank_{c}"] = df[c].rank(method="min").astype(int)
    return df.sort_values("ours").reset_index(drop=True)


def agreement(df: pd.DataFrame) -> dict:
    """Do the rankings agree? Kendall tau and the top pick under each."""
    tau_on, p_on = stats.kendalltau(df["rank_ours"], df["rank_naive"])
    tau_od, p_od = stats.kendalltau(df["rank_ours"], df["rank_dongli"])
    best_ours = df.loc[df["ours"].idxmin(), "model"]
    best_dl = df.loc[df["dongli"].idxmin(), "model"]
    return {
        "n_models": len(df),
        "kendall_tau_ours_vs_naive": float(tau_on),
        "kendall_tau_ours_vs_dongli": float(tau_od),
        "p_ours_vs_dongli": float(p_od),
        "best_under_ours": best_ours,
        "best_under_dongli": best_dl,
        "same_top_pick": bool(best_ours == best_dl),
        "identical_ranking_ours_naive": bool(
            (df["rank_ours"] == df["rank_naive"]).all()),
        "identical_ranking_ours_dongli": bool(
            (df["rank_ours"] == df["rank_dongli"]).all()),
    }
