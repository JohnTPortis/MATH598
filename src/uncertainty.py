"""Replicate-weight standard errors for PUMS estimates.

Implements the successive difference replicate (SDR) method in the Census
"2020-2024 ACS PUMS Accuracy of the Data" document:

    SE(X) = sqrt( 4/80 * sum_{r=1..80} (X_r - X)^2 )
    90% MOE = 1.645 * SE,   interval = X -/+ MOE, clipped to [0, 100]

Each replicate estimate X_r is computed exactly as the full-sample estimate
is, with replicate weight WGTPr in place of WGTP -- for a rate, numerator
AND denominator are both recomputed. Replicate weights can be negative, so
they are kept signed and never clipped.

Per the same document, these SEs are a lower bound on total error: they do
not include error from imputed values. They also break down at estimates of
exactly 0% or 100%, which are flagged rather than reported as precise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_REP = 80
Z90 = 1.645
REP_COLS = [f"WGTP{i}" for i in range(1, N_REP + 1)]
WEIGHT_COLS = ["WGTP"] + REP_COLS

# Reliability flag for a rate, in percentage points. An estimate is flagged on
# either absolute precision (MOE) or relative precision (CV): the MOE rule
# catches rates near 50% that CV alone would pass, and the CV rule catches
# small shares (e.g. the zero-income share) that a points-based MOE would
# pass. These cut-offs are a convention adopted here, not a Census rule.
MOE_CAUTION_PTS, MOE_IMPRECISE_PTS = 5.0, 10.0
CV_CAUTION, CV_IMPRECISE = 0.15, 0.30
RELIABLE, CAUTION, IMPRECISE = "reliable", "use with caution", "imprecise"


def group_totals(df: pd.DataFrame, keys: list[str] | None,
                 indicators: dict[str, np.ndarray]) -> tuple[pd.Index, dict]:
    """Weighted totals of each 0/1 indicator per group, for WGTP and all 80
    replicate weights.

    Returns (group index, {indicator name: array of shape (groups, 81)}),
    where column 0 uses WGTP and columns 1..80 use WGTP1..WGTP80.
    """
    W = df[WEIGHT_COLS].to_numpy(dtype=np.float64)
    if keys:
        key = df[keys[0]] if len(keys) == 1 else pd.MultiIndex.from_frame(df[keys])
        codes, index = pd.factorize(key, sort=True)
    else:
        codes, index = np.zeros(len(df), dtype=np.int64), pd.Index(["US"])

    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    starts = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
    Ws = W[order]
    totals = {}
    for name, ind in indicators.items():
        weighted = Ws * np.asarray(ind, dtype=np.float64)[order][:, None]
        totals[name] = np.add.reduceat(weighted, starts, axis=0)
    return index, totals


def _sdr_se(values: np.ndarray) -> np.ndarray:
    """SE from a (groups, 81) array of full-sample + replicate estimates."""
    est = values[:, :1]
    return np.sqrt(4 / N_REP * ((values[:, 1:] - est) ** 2).sum(axis=1))


def rate(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Percentage num/den for the full sample and every replicate."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den * 100
    # A replicate denominator at or below zero (possible with negative
    # replicate weights in a tiny group) makes that replicate meaningless.
    r[den <= 0] = np.nan
    return r


def flag(est: np.ndarray, moe: np.ndarray, cv: np.ndarray) -> np.ndarray:
    """Reliability label per estimate; boundary or undefined SEs are imprecise."""
    out = np.full(est.shape, RELIABLE, dtype=object)
    caution = (moe > MOE_CAUTION_PTS) | (cv > CV_CAUTION)
    imprecise = ((moe > MOE_IMPRECISE_PTS) | (cv > CV_IMPRECISE)
                 | ~np.isfinite(moe) | ~np.isfinite(cv)
                 | (est <= 0) | (est >= 100))
    out[caution] = CAUTION
    out[imprecise] = IMPRECISE
    return out


def rate_stats(prefix: str, r: np.ndarray) -> dict[str, np.ndarray]:
    """Estimate, SE, 90% MOE, clipped interval, CV and flag for a rate."""
    est = r[:, 0]
    se = _sdr_se(r)
    moe = Z90 * se
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = se / est
    return {
        f"{prefix}_se": se,
        f"{prefix}_moe": moe,
        f"{prefix}_lo": np.clip(est - moe, 0, 100),
        f"{prefix}_hi": np.clip(est + moe, 0, 100),
        f"{prefix}_cv": cv,
        f"{prefix}_flag": flag(est, moe, cv),
    }


def diff_stats(prefix: str, a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """b - a in percentage points, with an SE taken from the replicate-level
    differences (so the correlation between a and b is respected)."""
    d = b - a
    return {f"{prefix}_pts": d[:, 0], f"{prefix}_moe": Z90 * _sdr_se(d)}


def total_stats(prefix: str, t: np.ndarray) -> dict[str, np.ndarray]:
    """90% MOE for a weighted count."""
    return {f"{prefix}_moe": Z90 * _sdr_se(t)}
