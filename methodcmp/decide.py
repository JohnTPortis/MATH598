"""Apply the pre-registered decision rule mechanically.

The rule is section 6 of docs/comparison_plan.md, committed in 03c509a before
any comparison was run. It is implemented here as code rather than applied by
judgement, so that the conclusion follows from the numbers and cannot drift
toward whichever answer looks tidier.

    KEEP M0 if any of:
      |d| <= t_q                                   (inconclusive by Eq. 17)
      the paired bootstrap 90% interval contains 0
      the alternative's 90% coverage is outside [85, 95] while M0's is not
      the alternative wins overall but not in the smallest quartile

    ADOPT an alternative only if all of:
      d < -t_q
      the paired bootstrap 90% interval excludes 0
      90% coverage in [85, 95] and 95% coverage in [90, 98]
      the improvement holds in Q1 alone, with its own interval excluding 0
      R-hat < 1.01 on every monitored parameter
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COV90 = (85.0, 95.0)
COV95 = (90.0, 98.0)
RHAT_MAX = 1.01
BASELINE = "M0  covariates+pooling+state+similarity"
CANDIDATES = ("M1  SSD (Kawano et al.), core",
              "M1f SSD on M0's design",
              "M2  BYM on M0's design")


def evaluate(tab: pd.DataFrame, paired: pd.DataFrame,
             baseline: str = BASELINE,
             candidates: tuple = CANDIDATES) -> pd.DataFrame:
    """One row per candidate, with every criterion and the verdict."""
    t = tab.set_index(["model", "subset"])
    p = paired.set_index(["model", "subset"])
    base_cov90 = float(t.loc[(baseline, "all"), "coverage_90"])
    rows = []

    for m in candidates:
        if (m, "all") not in p.index:
            rows.append({"model": m, "verdict": "NOT FITTED"})
            continue
        pa, pq1 = p.loc[(m, "all")], p.loc[(m, "Q1")]
        ta = t.loc[(m, "all")]
        d, tq = float(pa["mean_diff"]), float(pa["threshold_tq"])
        c90, c95 = float(ta["coverage_90"]), float(ta["coverage_95"])
        rhat = float(ta["rhat_max"]) if np.isfinite(ta["rhat_max"]) else np.nan

        beats_tq = d < -tq
        excl0 = bool(pa["lo90"] > 0 or pa["hi90"] < 0)
        cov_ok = (COV90[0] <= c90 <= COV90[1]) and (COV95[0] <= c95 <= COV95[1])
        cov_bad_vs_base = (not (COV90[0] <= c90 <= COV90[1])) and \
            (COV90[0] <= base_cov90 <= COV90[1])
        q1_better = float(pq1["mean_diff"]) < 0
        q1_excl0 = bool(pq1["lo90"] > 0 or pq1["hi90"] < 0)
        conv_ok = (not np.isfinite(rhat)) or rhat < RHAT_MAX

        adopt = all([beats_tq, excl0, cov_ok, q1_better, q1_excl0, conv_ok])
        reasons = []
        if abs(d) <= tq:
            reasons.append("inconclusive: |d| <= t_q")
        if not excl0:
            reasons.append("bootstrap interval contains 0")
        if cov_bad_vs_base:
            reasons.append("coverage outside [85,95] while M0's is not")
        if not cov_ok and not cov_bad_vs_base:
            reasons.append("coverage outside the required band")
        if d < 0 and not q1_better:
            reasons.append("wins overall but not in Q1")
        if d < 0 and q1_better and not q1_excl0:
            reasons.append("Q1 interval contains 0")
        if not conv_ok:
            reasons.append(f"R-hat {rhat:.3f} >= {RHAT_MAX}")
        if d > 0:
            reasons.append("higher error than M0")

        rows.append({
            "model": m, "mean_diff": d, "threshold_tq": tq,
            "lo90": float(pa["lo90"]), "hi90": float(pa["hi90"]),
            "coverage_90": c90, "coverage_95": c95, "rhat_max": rhat,
            "q1_mean_diff": float(pq1["mean_diff"]),
            "beats_tq": beats_tq, "interval_excludes_zero": excl0,
            "coverage_ok": cov_ok, "q1_better": q1_better,
            "q1_excludes_zero": q1_excl0, "converged": conv_ok,
            "verdict": "ADOPT" if adopt else "KEEP M0",
            "why": "; ".join(reasons) if reasons else "all criteria met",
        })
    return pd.DataFrame(rows)


def headline(dec: pd.DataFrame) -> str:
    """The single recommendation that goes at the top of the deliverable."""
    if dec.empty:
        return "INCONCLUSIVE: no candidate was fitted."
    adopt = dec[dec.verdict == "ADOPT"]
    if len(adopt):
        best = adopt.sort_values("mean_diff").iloc[0]
        return f"ADOPT {best['model']}"
    # Did anything come close enough to call it inconclusive rather than lost?
    live = dec[dec.get("mean_diff", pd.Series(dtype=float)) < 0]
    if len(live):
        near = live[live.why.str.contains("inconclusive", na=False)]
        if len(near):
            return ("KEEP M0 (differences inconclusive by Dong & Li's "
                    "threshold; M0 is simpler)")
    return "KEEP M0"
