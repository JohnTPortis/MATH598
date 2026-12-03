"""Does the plan's trigger for M3 fire?

Section 6 of docs/comparison_plan.md: M3, a model adapted to the threshold
share, is fitted "only if M1 or M2 shows a specific, measurable failure on our
target --- concretely, one of: coverage outside [85, 95] traceable to areas
with rates above 90%; residual spatial autocorrelation still significant at
p < 0.05 after the spatial effect; or predictions outside [0, 100]."

**A mismatch in my own plan, stated rather than quietly resolved.** The second
trigger -- residual spatial autocorrelation -- is very likely to fire, since
Moran's I on the covariate residuals was already 0.158 at p = 0.001. But M3 as
the plan defines it is a *threshold-share* adaptation: a logit-scale or
binomial working model, which addresses a bounded functional and boundary
behaviour. It does nothing about residual spatial structure. Writing the rule,
I bundled a spatial diagnostic with a functional-form remedy.

So the triggers are evaluated and reported individually, and M3 is fitted only
if a trigger fires that M3 could actually fix: coverage traceable to high-rate
areas, or predictions out of range. If only the spatial trigger fires, that is
reported as an open finding -- the remedy it points to is more spatial
modelling, which is what M1 and M2 already are.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import uncertainty as U

from .decide import CANDIDATES
from .partb import per_area_errors

log = logging.getLogger("methodcmp.m3")

HIGH_RATE = 90.0
COV_BAND = (85.0, 95.0)


def evaluate(ctx: dict, spatial: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sp = spatial.set_index("series")
    y = ctx["y_full"]
    for name in CANDIDATES:
        if name not in ctx["results"]:
            rows.append({"model": name, "fitted": False})
            continue
        fit = ctx["results"][name]
        e = per_area_errors(fit, ctx)
        cov90 = 100 * float(np.mean(e["hit90"]))

        # Trigger 1: coverage outside the band AND traceable to high-rate areas
        hi = y > HIGH_RATE
        cov_bad = not (COV_BAND[0] <= cov90 <= COV_BAND[1])
        cov_hi = (100 * float(np.mean(e["hit90"][hi]))
                  if hi.sum() else float("nan"))
        traceable = bool(cov_bad and hi.sum() > 0
                         and np.isfinite(cov_hi) and cov_hi < COV_BAND[0])

        # Trigger 2: residual spatial autocorrelation still significant
        key = f"{name} residual"
        mi = sp.loc[key] if key in sp.index else None
        spatial_fires = bool(mi is not None and mi["p_value"] < 0.05
                             and mi["morans_i"] > 0)

        # Trigger 3: predictions out of range
        pred = fit["full"]["pred"]
        oor = int(np.sum((pred < 0) | (pred > 100)))
        lo = fit["full"]["lo90"]
        hi_i = fit["full"]["hi90"]
        oor_int = int(np.sum((lo < 0) | (hi_i > 100)))

        rows.append({
            "model": name, "fitted": True,
            "coverage_90": cov90,
            "coverage_90_high_rate_areas": cov_hi,
            "n_high_rate_areas": int(hi.sum()),
            "trigger1_coverage_traceable": traceable,
            "morans_i": float(mi["morans_i"]) if mi is not None else np.nan,
            "morans_p": float(mi["p_value"]) if mi is not None else np.nan,
            "trigger2_spatial": spatial_fires,
            "n_pred_out_of_range": oor,
            "n_interval_out_of_range": oor_int,
            "trigger3_out_of_range": bool(oor > 0),
            # Only triggers M3 could actually fix count toward fitting it.
            "fit_m3": bool(traceable or oor > 0),
        })
    return pd.DataFrame(rows)


def verdict(trig: pd.DataFrame) -> str:
    if trig.empty or "fit_m3" not in trig:
        return "M3 not evaluated."
    if bool(trig["fit_m3"].any()):
        which = ", ".join(trig.loc[trig.fit_m3, "model"])
        return (f"M3 IS triggered, by a failure M3 could fix, in: {which}. "
                f"Fit it and test it on areas not used to diagnose it.")
    sp = trig.get("trigger2_spatial")
    if sp is not None and bool(sp.any()):
        return ("M3 is NOT triggered. No candidate shows a coverage failure "
                "traceable to high-rate areas and none predicts outside "
                "[0,100]. Residual spatial autocorrelation does remain "
                "significant, but that points to more spatial modelling, "
                "which is what M1 and M2 already are, not to the "
                "threshold-share adaptation M3 was defined as.")
    return "M3 is NOT triggered: no specified failure fires."
