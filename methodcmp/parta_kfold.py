"""Part A, K-fold: does the number of folds decide which score wins?

At K = 2 the two held-out estimates are complementary halves of one sample, so
corr(yA, yB | S) = -1 exactly. That is the most adversarial case there is for a
covariance correction, and Dong & Li's own Appendix E notes the covariance term
is smaller at two folds. Their default is K = 5. So before concluding anything
about their score, it has to be run at the K it was designed for.

Everything else -- the finite populations, the real sample sizes, the real
adjacency, the calibrated true variance -- matches `parta.py`.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import SEED, scores
from .parta import (GAMMAS, SAMPLING_FRACTION, WEIGHT_CV, make_truth,
                    predict_all)

log = logging.getLogger("methodcmp.parta_kfold")


def split_folds(k: np.ndarray, n: np.ndarray, K: int, rng) -> tuple:
    """Split each area's realised sample into K folds, exactly.

    Sequential hypergeometrics: fold j takes `n_j` of the remaining units
    without replacement, carrying however many successes that implies. The
    result is an exact multivariate hypergeometric split, so the folds are a
    genuine partition of one realised sample.
    """
    n_area = len(n)
    k_rem, n_rem = k.copy(), n.copy()
    kf = np.zeros((K, n_area), dtype=np.int64)
    nf = np.zeros((K, n_area), dtype=np.int64)
    for j in range(K):
        # Remaining folds share what is left as evenly as possible.
        take = np.maximum(np.rint(n_rem / (K - j)).astype(np.int64), 1)
        take = np.minimum(take, n_rem - (K - j - 1))
        take = np.maximum(take, 1)
        got = rng.hypergeometric(np.maximum(k_rem, 0),
                                 np.maximum(n_rem - k_rem, 0), take)
        kf[j], nf[j] = got, take
        k_rem -= got
        n_rem -= take
    return kf, nf


def one_replicate(theta, n_eff, X, K, rng) -> dict:
    N = np.rint(n_eff / SAMPLING_FRACTION).astype(np.int64)
    Kpop = np.rint(N * theta / 100.0).astype(np.int64)
    k = rng.hypergeometric(Kpop, N - Kpop, n_eff)

    kf, nf = split_folds(k, n_eff, K, rng)
    k_tot, n_tot = kf.sum(0), nf.sum(0)

    y_fold = 100.0 * kf / nf
    psi_fold = np.maximum(y_fold * (100.0 - y_fold) / nf, 1e-6)

    # Training set for fold j is everything except fold j.
    y_train = 100.0 * (k_tot - kf) / (n_tot - nf)
    psi_train = np.maximum(
        y_train * (100.0 - y_train) / (n_tot - nf), 1e-6)

    preds = {}
    for j in range(K):
        for name, p in predict_all(y_train[j], psi_train[j], X).items():
            preds.setdefault(name, []).append(p)

    rows = {}
    for name, plist in preds.items():
        m = np.vstack(plist)                       # (K, n_area)
        true_mse = float(np.mean((m - theta[None, :]) ** 2))
        dl = scores.dongli_score_areas(y_fold, m)
        rows[name] = {
            "true_mse": true_mse,
            "naive": float(dl["naive"].mean()),
            "ours": float(dl["naive"].mean() - psi_fold.mean()),
            "dongli": float(dl["adjusted"].mean()),
            "mean_v": float(dl["v"].mean()),
            "mean_2c": float(2 * dl["c"].mean()),
            "mean_psi": float(psi_fold.mean()),
        }
    return rows


def run(areas: pd.DataFrame, Q, X: np.ndarray, *, K: int,
        n_reps: int = 300, target_var: float = 39.63,
        seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_eff = np.maximum(
        np.rint(areas["n"].to_numpy() / (1.0 + WEIGHT_CV ** 2)), 8
    ).astype(np.int64)
    # Every fold needs at least a couple of units.
    n_eff = np.maximum(n_eff, 2 * K)
    theta, _ = make_truth(X, Q, target_var, rng)
    log.info("Part A K-fold: K=%d, %d areas, %d reps", K, len(areas), n_reps)

    recs = []
    for r in range(n_reps):
        for name, vals in one_replicate(theta, n_eff, X, K, rng).items():
            recs.append({"rep": r, "K": K, "model": name, **vals})
    return pd.DataFrame(recs)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Bias of each score's model-to-model difference, and pick accuracy."""
    models = sorted(df.model.unique())
    names = ("naive", "ours", "dongli")
    wide = {s: df.pivot(index="rep", columns="model", values=s)
            for s in names}
    truth = df.pivot(index="rep", columns="model", values="true_mse")
    rows = []
    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            td = truth[m1] - truth[m2]
            for s in names:
                sd = wide[s][m1] - wide[s][m2]
                err = sd - td
                rows.append({
                    "K": int(df.K.iloc[0]), "m1": m1, "m2": m2, "score": s,
                    "true_diff": td.mean(), "bias": err.mean(),
                    "pick_correct_pct": 100 * float(
                        np.mean(np.sign(sd) == np.sign(td))),
                })
    return pd.DataFrame(rows)
