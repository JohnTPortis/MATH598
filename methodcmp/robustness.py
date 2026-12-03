"""Part A, stress-tested: where does our score stop winning?

Part A's result is simulation-based and conditional on how that simulation was
built. Three of its assumptions are the ones that could carry the conclusion,
so each is relaxed here and the comparison re-run:

1. **Spatial strength.** Part A split the residual between-area variance evenly
   between a spatially correlated and an independent component. `strong_spatial`
   puts all of it in the spatial component and raises the total.

2. **Unequal weights.** Part A replaced the weights with an effective sample
   size `n/(1+CV_w^2)`. `weighted` drops that shortcut entirely: households
   carry weights drawn from the real WGTP distribution, the estimator is the
   Hajek ratio, and its variance is the linearisation estimator.

3. **Clustering.** This is the one that matters most, because Dong & Li's score
   is *built* for a two-stage cluster design. PUMS has no clusters -- the ACS
   draws a systematic sample of addresses and the file carries no PSU -- but if
   it did, their correction should come into its own. `clustered` builds
   households into clusters with an intra-cluster correlation and samples
   clusters first, then households. Two split rules are compared: splitting
   households (ours, and their preferred SSU rule) and assigning whole clusters
   to folds (their supplementary PSU variant).

   In the clustered scenarios psi is computed two ways -- a household-level
   estimator that ignores clustering, and an ultimate-cluster estimator that
   does not -- because a score that subtracts the wrong variance is the real
   risk when clustering is present and unmodelled.

Nothing here is tuned after seeing a result, and `decide.py` is untouched:
this speaks only to Part A's robustness, not to Part B's verdict.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import SEED, scores
from .parta import GAMMAS, WEIGHT_CV, make_truth, predict_all

log = logging.getLogger("methodcmp.robustness")

SCENARIOS = {
    # name:            (spatial_share, weighted, icc, cluster_size, frac)
    "base":             dict(spatial_share=0.5, weighted=False, icc=0.0,
                             cluster_size=1,  frac=0.10, var_mult=1.0),
    "strong_spatial":   dict(spatial_share=1.0, weighted=False, icc=0.0,
                             cluster_size=1,  frac=0.10, var_mult=1.5),
    "weighted":         dict(spatial_share=0.5, weighted=True,  icc=0.0,
                             cluster_size=1,  frac=0.10, var_mult=1.0),
    "clustered_icc10":  dict(spatial_share=0.5, weighted=True,  icc=0.10,
                             cluster_size=8,  frac=0.10, var_mult=1.0),
    "clustered_icc30":  dict(spatial_share=0.5, weighted=True,  icc=0.30,
                             cluster_size=8,  frac=0.10, var_mult=1.0),
    # Their Remark 1: two INDEPENDENT samples rather than a split of one. The
    # boundary case where b_i = 0, so the two scores should coincide and both
    # be unbiased. Included to locate where our advantage disappears.
    "independent":      dict(spatial_share=0.5, weighted=False, icc=0.0,
                             cluster_size=1,  frac=0.10, var_mult=1.0,
                             independent=True),
}


# --------------------------------------------------------------------------
# Population
# --------------------------------------------------------------------------
def build_population(theta: np.ndarray, n_samp: np.ndarray, cfg: dict,
                     rng) -> dict:
    """A fixed finite population per area, as a flat array with offsets.

    Cluster membership and an intra-cluster correlation are induced by a
    cluster-level latent shift: within a cluster the burden probability is
    pushed up or down together, which is what an ICC means in practice.
    """
    N = np.maximum(np.rint(n_samp / cfg["frac"]).astype(np.int64),
                   n_samp + 4)
    m = max(int(cfg["cluster_size"]), 1)
    # Round each area's population up to a whole number of clusters.
    n_clu = np.maximum(np.ceil(N / m).astype(np.int64), 2)
    N = n_clu * m

    off = np.concatenate([[0], np.cumsum(N)])
    total = int(off[-1])
    area_of = np.repeat(np.arange(len(N)), N)
    clu_local = np.concatenate([np.repeat(np.arange(c), m) for c in n_clu])

    p = theta[area_of] / 100.0
    if cfg["icc"] > 0:
        # Latent-normal construction: a shared cluster shock with variance
        # rho and an idiosyncratic part with variance 1-rho reproduces an
        # ICC of rho on the latent scale.
        rho = float(cfg["icc"])
        thr = _probit(p)
        shock = rng.standard_normal(int(n_clu.sum()))
        shock_long = np.repeat(shock, m)
        latent = (np.sqrt(rho) * shock_long
                  + np.sqrt(1 - rho) * rng.standard_normal(total))
        # Keep the area's marginal mean at p: P(latent < thr) = p.
        val = (latent < thr).astype(np.float64)
    else:
        val = (rng.random(total) < p).astype(np.float64)

    if cfg["weighted"]:
        # Lognormal weights matched to the real WGTP coefficient of variation.
        s2 = np.log(1.0 + WEIGHT_CV ** 2)
        w = np.exp(rng.normal(-0.5 * s2, np.sqrt(s2), total))
    else:
        w = np.ones(total)

    # The truth is the WEIGHTED population mean, which is what the weighted
    # estimator is unbiased for.
    truth = np.array([
        100.0 * np.average(val[off[a]:off[a + 1]],
                           weights=w[off[a]:off[a + 1]])
        for a in range(len(N))])
    return {"val": val, "w": w, "off": off, "N": N, "n_clu": n_clu,
            "m": m, "clu_local": clu_local, "truth": truth}


def _probit(p: np.ndarray) -> np.ndarray:
    from scipy.special import ndtri
    return ndtri(np.clip(p, 1e-6, 1 - 1e-6))


# --------------------------------------------------------------------------
# Sampling and folding
# --------------------------------------------------------------------------
def draw(pop: dict, n_samp: np.ndarray, cfg: dict, K: int, rule: str,
         rng) -> dict:
    """One realised sample per area, split into K folds by `rule`.

    `rule` is 'ssu' (split households, which is both our rule and Dong &
    Li's preferred one) or 'psu' (assign whole clusters to folds, their
    supplementary variant).
    """
    n_area = len(n_samp)
    off, m = pop["off"], pop["m"]
    y = np.zeros((K, n_area))
    psi_hh = np.zeros((K, n_area))
    psi_clu = np.zeros((K, n_area))
    y_tr = np.zeros((K, n_area))
    psi_tr = np.zeros((K, n_area))

    independent = bool(cfg.get("independent", False))

    for a in range(n_area):
        lo, hi = off[a], off[a + 1]
        v, w = pop["val"][lo:hi], pop["w"][lo:hi]
        nc = int(pop["n_clu"][a])
        want = int(n_samp[a])

        if independent:
            # Each fold's validation sample and its training sample are drawn
            # independently from the population, so no realised sampling error
            # is shared between them and b_i = 0.
            half = max(want // 2, 2)
            for j in range(K):
                iv = rng.permutation(hi - lo)[:half]
                it = rng.permutation(hi - lo)[:half]
                y[j, a] = _hajek(v[iv], w[iv])
                psi_hh[j, a] = _var_hajek(v[iv], w[iv])
                psi_clu[j, a] = psi_hh[j, a]
                y_tr[j, a] = _hajek(v[it], w[it])
                psi_tr[j, a] = _var_hajek(v[it], w[it])
            continue

        if cfg["icc"] > 0:
            # Two-stage: sample clusters, then all households in them.
            c_take = max(int(round(want / m)), 2)
            c_take = min(c_take, nc)
            csel = rng.permutation(nc)[:c_take]
            idx = (csel[:, None] * m + np.arange(m)[None, :]).ravel()
            cid = np.repeat(np.arange(c_take), m)
        else:
            idx = rng.permutation(hi - lo)[:want]
            cid = np.arange(len(idx))

        sv, sw, scid = v[idx], w[idx], cid
        ns = len(sv)

        if rule == "psu" and cfg["icc"] > 0:
            units = np.unique(scid)
            fold_of_unit = rng.permutation(len(units)) % K
            fold = fold_of_unit[scid]
        else:
            fold = rng.permutation(ns) % K

        for j in range(K):
            inj = fold == j
            if inj.sum() < 2 or (~inj).sum() < 2:
                y[j, a] = np.nan
                continue
            y[j, a] = _hajek(sv[inj], sw[inj])
            psi_hh[j, a] = _var_hajek(sv[inj], sw[inj])
            psi_clu[j, a] = _var_cluster(sv[inj], sw[inj], scid[inj])
            y_tr[j, a] = _hajek(sv[~inj], sw[~inj])
            psi_tr[j, a] = _var_hajek(sv[~inj], sw[~inj])

    return {"y": y, "psi_hh": psi_hh, "psi_clu": psi_clu,
            "y_tr": y_tr, "psi_tr": psi_tr}


def _hajek(v, w):
    return 100.0 * float(np.sum(w * v) / np.sum(w))


def _var_hajek(v, w):
    """Linearisation variance of the Hajek ratio, in percentage points^2."""
    sw = np.sum(w)
    p = np.sum(w * v) / sw
    return float(1e4 * np.sum(w ** 2 * (v - p) ** 2) / sw ** 2)


def _var_cluster(v, w, cid):
    """Ultimate-cluster variance: between-cluster, so it carries the ICC."""
    sw = np.sum(w)
    p = np.sum(w * v) / sw
    z = w * (v - p)
    units, inv = np.unique(cid, return_inverse=True)
    tc = np.bincount(inv, weights=z)
    C = len(units)
    if C < 2:
        return _var_hajek(v, w)
    return float(1e4 * C / (C - 1) * np.sum((tc - tc.mean()) ** 2) / sw ** 2)


# --------------------------------------------------------------------------
def one_rep(pop: dict, n_samp: np.ndarray, X: np.ndarray, cfg: dict,
            K: int, rule: str, rng) -> list[dict]:
    s = draw(pop, n_samp, cfg, K, rule, rng)
    good = np.all(np.isfinite(s["y"]), axis=0) & np.all(s["psi_hh"] > 0, 0)
    if good.sum() < 50:
        return []
    theta = pop["truth"][good]
    Xg = X[good]

    preds = {}
    for j in range(K):
        for name, p in predict_all(s["y_tr"][j][good],
                                   s["psi_tr"][j][good], Xg).items():
            preds.setdefault(name, []).append(p)

    yj = s["y"][:, good]
    rows = []
    for name, plist in preds.items():
        m = np.vstack(plist)
        true_mse = float(np.mean((m - theta[None, :]) ** 2))
        dl = scores.dongli_score_areas(yj, m)
        rows.append({
            "model": name, "true_mse": true_mse,
            "naive": float(dl["naive"].mean()),
            "ours_hh": float(dl["naive"].mean()
                             - s["psi_hh"][:, good].mean()),
            "ours_clu": float(dl["naive"].mean()
                              - s["psi_clu"][:, good].mean()),
            "dongli": float(dl["adjusted"].mean()),
        })
    return rows


SCORE_COLS = ("naive", "ours_hh", "ours_clu", "dongli")


def run_scenario(areas: pd.DataFrame, Q, X: np.ndarray, name: str, *,
                 K: int = 2, rule: str = "ssu", n_reps: int = 150,
                 seed: int = SEED) -> pd.DataFrame:
    cfg = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    n_samp = np.maximum(areas["n"].to_numpy().astype(np.int64), 2 * K + 4)
    if not cfg["weighted"]:
        n_samp = np.maximum(
            np.rint(n_samp / (1.0 + WEIGHT_CV ** 2)).astype(np.int64),
            2 * K + 4)

    theta0, _ = make_truth(X, Q, 39.63 * cfg["var_mult"], rng,
                           covariate_share=0.5)
    # Re-weight the residual between spatial and independent as the scenario
    # asks. make_truth splits it evenly, so a pure-spatial variant is drawn
    # by calling it with the spatial share folded into the covariate share.
    if cfg["spatial_share"] != 0.5:
        theta0 = _respatialise(theta0, X, Q, cfg, rng)

    pop = build_population(theta0, n_samp, cfg, rng)
    log.info("scenario %-16s K=%d rule=%s: %d areas, pop %s, reps %d",
             name, K, rule, len(areas), f"{int(pop['N'].sum()):,}", n_reps)

    recs = []
    for r in range(n_reps):
        for row in one_rep(pop, n_samp, X, cfg, K, rule, rng):
            recs.append({"scenario": name, "K": K, "rule": rule,
                         "rep": r, **row})
    return pd.DataFrame(recs)


def _respatialise(theta, X, Q, cfg, rng):
    """Rebuild the residual as purely spatial, keeping the covariate part."""
    n = len(theta)
    Qd = Q.toarray() if hasattr(Q, "toarray") else np.asarray(Q)
    Cov = np.linalg.inv(Qd + np.ones((n, n)) / n)
    Cov = Cov - Cov @ np.ones((n, 1)) @ np.ones((1, n)) @ Cov / Cov.sum()
    L = np.linalg.cholesky(Cov + 1e-10 * np.eye(n))
    tv = 39.63 * cfg["var_mult"]
    Xc = X[:, 1:]
    b = rng.standard_normal(Xc.shape[1])
    sig = Xc @ b
    sig = sig / sig.std() * np.sqrt(tv * 0.5)
    sp = L @ rng.standard_normal(n)
    sp = sp / sp.std() * np.sqrt(tv * 0.5)
    return np.clip(55.0 + sig + sp, 2.0, 98.0)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Bias of each score's model difference, and pick accuracy."""
    out = []
    for (scen, K, rule), g in df.groupby(["scenario", "K", "rule"]):
        models = sorted(g.model.unique())
        wide = {s: g.pivot(index="rep", columns="model", values=s)
                for s in SCORE_COLS}
        truth = g.pivot(index="rep", columns="model", values="true_mse")
        for s in SCORE_COLS:
            bs, pk = [], []
            for i, m1 in enumerate(models):
                for m2 in models[i + 1:]:
                    td = truth[m1] - truth[m2]
                    sd = wide[s][m1] - wide[s][m2]
                    bs.append(float((sd - td).mean()))
                    pk.append(100 * float(np.mean(np.sign(sd) == np.sign(td))))
            lvl = float(np.mean(np.abs(
                [(wide[s][m] - truth[m]).mean() for m in models])))
            lvl_sp = float(np.ptp(
                [(wide[s][m] - truth[m]).mean() for m in models]))
            out.append({"scenario": scen, "K": K, "rule": rule, "score": s,
                        "mean_abs_bias": float(np.mean(np.abs(bs))),
                        "pick_correct_pct": float(np.mean(pk)),
                        "level_mean_abs_bias": lvl,
                        "level_bias_spread": lvl_sp})
    return pd.DataFrame(out)
