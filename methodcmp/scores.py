"""The two validation scores, and Dong & Li's inconclusive threshold.

Our current score (src/models.py `score`) subtracts the held-out sampling
variance from the raw squared error:

    ours = mean( (pred - y_test)^2 ) - k * mean(psi_test)

Dong & Li (2026) Theorem 2, Eq. (13), subtracts an *empirical, per-area*
variance and adds a model-specific covariance penalty:

    theirs_i = (1/K) sum_k (m_i^(-k) - y_i^(k))^2  -  v_i  +  2 c_i

At K = 2 the paper's Eqs. (11)-(12) collapse to closed form. Writing yA, yB for
the two half-sample direct estimates, mA for the model fitted on B and
predicting held-out A, and mB for the model fitted on A predicting held-out B:

    ybar^w = (yA + yB)/2,   so each deviation is +-(yA - yB)/2
    ybar^M = (mA + mB)/2,   so each deviation is +-(mA - mB)/2

    v_i = (yA - yB)^2 / 4
    c_i = (yA - yB)(mA - mB) / 4

both derived in docs/comparison_plan.md section 3.2 and unit-tested in
`test_scores.py` against the general K-fold formula.

Note what differs. `v_i` is an unbiased but very noisy per-area estimate built
from a single difference; our `k * mean(psi)` is model-based, stable, and
relies on the SDR variances being right up to one global factor. Which is
better behaved is the whole content of Part A, and is measured, not argued.
"""

from __future__ import annotations

import numpy as np


def our_score(pred: np.ndarray, y_test: np.ndarray, psi_test: np.ndarray,
              k: float = 1.0) -> float:
    """Our current score: raw error minus the calibrated held-out variance."""
    raw = float(np.mean((pred - y_test) ** 2))
    return raw - k * float(np.mean(psi_test))


def fold_quantities(y: np.ndarray) -> np.ndarray:
    """`v_hat` from Eq. (11) for K folds; `y` is (K, n)."""
    ybar = y.mean(axis=0)
    return np.mean((y - ybar) ** 2, axis=0)


def fold_covariance(y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """`c_hat` from Eq. (12) for K folds; `y`, `m` are (K, n)."""
    return np.mean((y - y.mean(axis=0)) * (m - m.mean(axis=0)), axis=0)


def dongli_score_areas(y: np.ndarray, m: np.ndarray) -> dict:
    """Per-area adjusted score, Eq. (13), for K folds.

    `y[k]` is the direct estimate from fold k; `m[k]` is the model fitted with
    fold k held out, predicting fold k. Returns the naive and adjusted scores
    per area alongside `v_hat` and `c_hat`.
    """
    y = np.atleast_2d(np.asarray(y, dtype=float))
    m = np.atleast_2d(np.asarray(m, dtype=float))
    if y.shape != m.shape:
        raise ValueError(f"y {y.shape} and m {m.shape} must match")
    naive = np.mean((m - y) ** 2, axis=0)
    v = fold_quantities(y)
    c = fold_covariance(y, m)
    return {"naive": naive, "adjusted": naive - v + 2.0 * c, "v": v, "c": c}


def dongli_score_k2(yA, yB, mA, mB) -> dict:
    """The K = 2 closed form, derived in the plan's section 3.2.

    `mA` is the model fitted on half B and predicting held-out half A.

    Two normalisations are returned. `adjusted` is the paper's, with the 1/K
    of Eqs. (11)-(12) exactly as published. `adjusted_unb` replaces it with
    1/(K-1), i.e. the unbiased sample variance and covariance -- **our
    variant, not theirs.** At K = 2 that doubles both correction terms.

    Why keep both. Eq. (11)'s 1/K makes `v_hat` estimate ((K-1)/K) var, which
    at K = 2 is half the held-out variance, so the paper's score does not
    estimate the level of the MSE. It is not meant to: Theorem 2's claim is
    about the score *difference* (Eq. 14), and the paper says plainly that
    `v_i` "is a constant across models", so it cancels there. `c_hat` is
    model-specific and does not cancel, which is why the normalisation is
    worth measuring rather than assuming. Part A measures both.
    """
    yA, yB = np.asarray(yA, float), np.asarray(yB, float)
    mA, mB = np.asarray(mA, float), np.asarray(mB, float)
    dy, dm = yA - yB, mA - mB
    naive = 0.5 * ((mA - yA) ** 2 + (mB - yB) ** 2)
    v = dy ** 2 / 4.0
    c = dy * dm / 4.0
    return {"naive": naive,
            "adjusted": naive - v + 2.0 * c,
            "adjusted_unb": naive - 2.0 * v + 4.0 * c,
            "v": v, "c": c}


def threshold(var_direct: np.ndarray, var_m1: np.ndarray,
              var_m2: np.ndarray, q: np.ndarray | None = None) -> float:
    """Dong & Li's inconclusive threshold, Eq. (17) aggregated by Theorem 3.

        t_i = 2 sqrt( 2 var(direct_i) ( var(M1_i) + var(M2_i) ) )
        t_q = sum_i q_i t_i

    `q` defaults to equal weights 1/n, matching an unweighted mean score.
    """
    var_direct = np.asarray(var_direct, float)
    n = len(var_direct)
    if q is None:
        q = np.full(n, 1.0 / n)
    t_i = 2.0 * np.sqrt(2.0 * var_direct
                        * (np.asarray(var_m1, float)
                           + np.asarray(var_m2, float)))
    return float(np.sum(q * t_i))


def paired_bootstrap(diff: np.ndarray, n_boot: int = 2000,
                     seed: int = 20261012,
                     level: float = 0.90) -> dict:
    """Bootstrap interval for the mean of a paired per-area difference."""
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"),
                "hi": float("nan"), "p_better": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    a = (1.0 - level) / 2.0
    return {
        "mean": float(diff.mean()),
        "lo": float(np.quantile(means, a)),
        "hi": float(np.quantile(means, 1.0 - a)),
        # Share of resamples in which the first model has the lower score.
        "p_better": float(np.mean(means < 0)),
    }
