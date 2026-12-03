"""How much of the variation between PUMAs is real, and what that rests on.

The direct burden estimates are noisy, so the spread between PUMAs is wider
than the spread of the underlying rates. The reliability is the share of the
observed variance that is real.

**Derivation.** Write the direct estimate for area a as

    y_a = theta_a + e_a,    E[e_a] = 0,    Var(e_a) = psi_a

where theta_a is the true rate and psi_a is the known sampling variance, taken
from the replicate weights as (MOE / 1.645)^2. If the sampling error is
independent of the true rate, then

    Var(y) = Var(theta) + E[psi]

so Var(theta) = Var(y) - mean(psi), and

    reliability = Var(theta) / Var(y) = 1 - mean(psi) / Var(y)

**What it is used for.** Two things, both of which inherit its assumptions:

1. Attenuation. Random error in y pulls any correlation toward zero, so a
   measured r understates the relationship by a factor of sqrt(reliability).
   The corrected value is r / sqrt(reliability).
2. Reading an R-squared. A regression's R-squared is a share of the *observed*
   variance. Dividing by the reliability rescales it to a share of the true
   between-area variance -- and that division amplifies every assumption
   below, so both numbers are always reported.

**Assumptions, and which way each one bites.**

A1. *psi is the full error variance.* It is not. The Census accuracy document
    states replicate standard errors exclude error from imputation, and
    imputation is heavy here. Understating psi makes reliability look HIGHER
    than it is, so 0.52 is an upper bound and the attenuation correction is
    conservative.
A2. *Sampling error is independent of the true rate.* Small-sample PUMAs have
    both larger psi and, plausibly, atypical rates. Any correlation between
    them biases the estimate in an unknown direction.
A3. *Errors are independent across areas.* Replicate weights are built from a
    systematic sample sorted geographically, so neighbouring areas' errors may
    be mildly dependent.
A4. *Var(y) is known.* It is estimated from the same areas, so the reliability
    carries its own sampling uncertainty, reported here as a bootstrap
    interval.

For the attenuation correction specifically, two more:

B1. *The covariate is measured without error.* It is not, but it comes from
    the whole-PUMA sample rather than the senior renter subsample, so its
    error is far smaller. Covariate error attenuates too, so correcting only
    for the outcome makes the corrected r a floor.
B2. *Measurement error in y is uncorrelated with the covariate.* Plausible for
    sampling error, which depends on sample size rather than on density or
    income -- though sample size is itself related to both.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import national, uncertainty as U

log = logging.getLogger("reliability")

OUT_DIR = national.OUT_DIR
RELIABILITY_CSV = OUT_DIR / "reliability.csv"

N_BOOTSTRAP = 2000
RNG_SEED = 20261012


def components(y: np.ndarray, moe: np.ndarray) -> dict:
    """The pieces of the reliability calculation, each reported separately."""
    psi = (moe / U.Z90) ** 2
    var_obs = float(np.var(y, ddof=1))
    mean_psi = float(np.mean(psi))
    var_true = var_obs - mean_psi
    return {
        "n_areas": int(len(y)),
        "sd_observed": float(np.sqrt(var_obs)),
        "mean_sampling_se": float(np.sqrt(mean_psi)),
        "sd_true_implied": float(np.sqrt(var_true)) if var_true > 0 else float("nan"),
        "var_observed": var_obs,
        "mean_sampling_var": mean_psi,
        "var_true_implied": var_true,
        "reliability": var_true / var_obs if var_obs > 0 else float("nan"),
    }


def bootstrap_interval(y: np.ndarray, moe: np.ndarray,
                       n: int = N_BOOTSTRAP) -> tuple[float, float]:
    """90% interval for the reliability, resampling areas with replacement.

    This covers assumption A4 only -- that Var(y) is estimated rather than
    known. It says nothing about A1 to A3, which are not resampling questions.
    """
    rng = np.random.default_rng(RNG_SEED)
    psi = (moe / U.Z90) ** 2
    idx = rng.integers(0, len(y), size=(n, len(y)))
    yb, pb = y[idx], psi[idx]
    var_obs = yb.var(axis=1, ddof=1)
    rel = 1.0 - pb.mean(axis=1) / var_obs
    return float(np.quantile(rel, 0.05)), float(np.quantile(rel, 0.95))


def sensitivity(y: np.ndarray, moe: np.ndarray,
                understatement: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30)
                ) -> pd.DataFrame:
    """Reliability if the replicate variances understate the true error.

    Assumption A1 is the one most likely to be wrong, and it is one-sided:
    imputation error is missing from psi, so the true psi is larger and the
    true reliability lower. Each row inflates psi by the stated fraction.
    """
    psi = (moe / U.Z90) ** 2
    var_obs = float(np.var(y, ddof=1))
    rows = []
    for u in understatement:
        mp = float(np.mean(psi)) * (1.0 + u)
        rel = (var_obs - mp) / var_obs
        rows.append({
            "psi_inflated_by_pct": u * 100,
            "reliability": rel,
            "attenuation_factor": np.sqrt(rel) if rel > 0 else np.nan,
            "r_0_363_becomes": 0.3632 / np.sqrt(rel) if rel > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def report(df: pd.DataFrame, y_col: str = "burden_rate_pct",
           moe_col: str = "burden_moe") -> pd.DataFrame:
    """Full reliability report: components, interval, subsets, sensitivity."""
    y = df[y_col].to_numpy(float)
    moe = df[moe_col].to_numpy(float)

    comp = components(y, moe)
    lo, hi = bootstrap_interval(y, moe)
    comp["reliability_ci_lo"], comp["reliability_ci_hi"] = lo, hi

    log.info("=" * 78)
    log.info("RELIABILITY OF THE DIRECT PUMA BURDEN ESTIMATES")
    log.info("=" * 78)
    log.info("  areas                       %d", comp["n_areas"])
    log.info("  observed SD between PUMAs   %.2f points", comp["sd_observed"])
    log.info("  mean sampling SE            %.2f points", comp["mean_sampling_se"])
    log.info("  implied true SD             %.2f points", comp["sd_true_implied"])
    log.info("  reliability                 %.3f  (90%% bootstrap %.3f to %.3f)",
             comp["reliability"], lo, hi)

    # Subsets: the estimate should not depend heavily on the noisiest areas.
    rows = [{"subset": "all areas", **comp}]
    for name, mask in [("excluding imprecise", df.burden_flag != "imprecise"),
                       ("sample >= 100", df.n_unweighted >= 100),
                       ("sample >= 200", df.n_unweighted >= 200)]:
        m = mask.to_numpy()
        if m.sum() < 30:
            continue
        c = components(y[m], moe[m])
        c["subset"] = name
        rows.append(c)
        log.info("  %-22s n=%4d  reliability %.3f", name, c["n_areas"], c["reliability"])

    out = pd.DataFrame(rows)
    sens = sensitivity(y, moe)
    log.info("  sensitivity to psi understating the true error:")
    for r in sens.itertuples():
        log.info("    psi +%2.0f%%  ->  reliability %.3f, r=+0.363 corrects to %+.3f",
                 r.psi_inflated_by_pct, r.reliability, r.r_0_363_becomes)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(RELIABILITY_CSV, index=False)
    sens.to_csv(OUT_DIR / "reliability_sensitivity.csv", index=False)
    log.info("Wrote %s and reliability_sensitivity.csv", RELIABILITY_CSV.name)
    return out
