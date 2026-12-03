"""Part B: which model produces better estimates of our target?

Our target is the senior renter housing cost burden rate as a threshold share
by PUMA. Every model sees the same areas, the same covariates, the same
half-sample splits, the same seeds, and is scored with the score Part A chose.

Candidates, per docs/comparison_plan.md section 4:

  M0        our current model, unchanged: frequentist Fay-Herriot with REML,
            core covariates + state dummies + similarity-group dummies
  M1        Kawano et al.'s SSD, core covariates -- closest to their original
  M1_full   SSD on M0's full design, so M0 and M1_full differ ONLY in the
            random-effects structure. My addition, not in their paper.
  M2        BYM on M0's full design: a spatial random effect and nothing else

Kawano et al.'s own comparison set is reproduced on our data as well -- FH,
BYM and Datta-Mandal on the core covariates -- because that is the only honest
way to tell whether a gain comes from spatial dependence, from spike-and-slab
selection, or from the two together. Their Table 1 has BYM alone *worse* than
plain FH, so this is a real prediction and not bookkeeping.
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np
import pandas as pd

from src import models as M
from src import uncertainty as U

from . import SEED, bayes, data, scores

log = logging.getLogger("methodcmp.partb")

# The pre-registered sampler settings. Three of the five Bayesian fits failed
# the R-hat < 1.01 criterion at these lengths, so the refit runs the same code
# with longer chains, set through the environment rather than by editing these
# numbers: the pre-registered values stay on the page, and the override that
# produced any given set of outputs is recorded in the run log.
def _env(name: str, default: int) -> int:
    v = os.environ.get(f"METHODCMP_{name}")
    return default if v is None else int(v)


N_ITER_HALF = _env("N_ITER_HALF", 3000)
BURN_HALF = _env("BURN_HALF", 1000)
N_ITER_FULL = _env("N_ITER_FULL", 2000)       # per chain
BURN_FULL = _env("BURN_FULL", 700)
N_CHAINS_FULL = _env("N_CHAINS_FULL", 2)
Z95 = 1.959963984540054


# --------------------------------------------------------------------------
# Model fitting, on an arbitrary (y, psi) so halves and the full sample share
# exactly one code path.
# --------------------------------------------------------------------------
def fit_one(spec: dict, y: np.ndarray, psi: np.ndarray,
            Xs: dict, Q, seed: int, n_iter: int, burn: int) -> dict:
    """Fit one specification and return prediction, variance and intervals."""
    X = Xs[spec["design"]]
    t0 = time.time()
    if spec["kind"] == "freq":
        f = M.fit_fh(y, X, psi)
        out = {"pred": f["eblup"], "var": f["mse"],
               "converged": f["converged"], "sigma2_u": f["sigma2_u"],
               "lo90": f["eblup"] - U.Z90 * np.sqrt(f["mse"]),
               "hi90": f["eblup"] + U.Z90 * np.sqrt(f["mse"]),
               "trace": None}
    else:
        f = bayes.fit(y, X, psi, model=spec["kind"], Q=Q,
                      n_iter=n_iter, burn=burn, seed=seed)
        out = {"pred": f["pred"], "var": f["mse"], "converged": True,
               "sigma2_u": np.nan, "lo90": f["q05"], "hi90": f["q95"],
               "trace": f["trace"]}
    out["runtime_s"] = time.time() - t0
    return out


SPECS = {
    "M0  covariates+pooling+state+similarity": {"kind": "freq", "design": "full"},
    "M1  SSD (Kawano et al.), core":           {"kind": "ssd",  "design": "core"},
    "M1f SSD on M0's design":                  {"kind": "ssd",  "design": "full"},
    "M2  BYM on M0's design":                  {"kind": "bym",  "design": "full"},
    "--  FH (Bayes), core":                    {"kind": "fh",   "design": "core"},
    "--  BYM, core":                           {"kind": "bym",  "design": "core"},
    "--  Datta-Mandal, core":                  {"kind": "dm",   "design": "core"},
}


# --------------------------------------------------------------------------
def run(df: pd.DataFrame, adj: dict, *, k: float, seed: int = SEED,
        specs: dict | None = None, quick: bool = False) -> dict:
    """Half-sample scoring in both directions, plus a full-sample fit."""
    specs = specs or SPECS
    Q = adj["Q"]
    Xs = {"core": data.design_matrix(df, "core")[0],
          "full": data.design_matrix(df, "full")[0]}

    yA = df["y0"].to_numpy()
    yB = df["y1"].to_numpy()
    psiA = k * df["psi0"].to_numpy()
    psiB = k * df["psi1"].to_numpy()
    y_full = df["burden_rate_pct"].to_numpy()
    psi_full = data.full_sample_psi(df, k)
    n = df["n"].to_numpy()
    quart = data.size_quartiles(n)

    n_iter = 400 if quick else N_ITER_HALF
    burn = 150 if quick else BURN_HALF
    n_iter_f = 400 if quick else N_ITER_FULL
    burn_f = 150 if quick else BURN_FULL

    results = {}
    for name, spec in specs.items():
        log.info("=== %s ===", name)
        try:
            # Fitted on A, predicts held-out B; and the mirror image. Both
            # directions are needed for the per-area fold quantities and to
            # keep the comparison symmetric.
            fA = fit_one(spec, yA, psiA, Xs, Q, seed, n_iter, burn)
            fB = fit_one(spec, yB, psiB, Xs, Q, seed + 1, n_iter, burn)
            chains = []
            for ci in range(1 if quick else N_CHAINS_FULL):
                chains.append(fit_one(spec, y_full, psi_full, Xs, Q,
                                      seed + 10 + ci, n_iter_f, burn_f))
            full = chains[0]
            rhat = np.nan
            if len(chains) > 1 and chains[0]["trace"] is not None:
                r = bayes.gelman_rubin([c["trace"] for c in chains])
                rhat = float(np.nanmax(r))
            results[name] = {
                "spec": spec, "fA": fA, "fB": fB, "full": full,
                "rhat_max": rhat,
                "runtime_s": fA["runtime_s"] + fB["runtime_s"]
                + sum(c["runtime_s"] for c in chains),
            }
            data.attempt_log({"stage": "partB", "model": name,
                              "kind": spec["kind"], "design": spec["design"],
                              "seed": seed, "outcome": "fitted",
                              "rhat_max": rhat,
                              "runtime_s": results[name]["runtime_s"]})
        except Exception as exc:                      # noqa: BLE001
            log.error("%s FAILED: %s: %s", name, type(exc).__name__, exc)
            data.attempt_log({"stage": "partB", "model": name,
                              "kind": spec["kind"], "design": spec["design"],
                              "seed": seed, "outcome": f"FAILED {exc}"})
    return {"results": results, "yA": yA, "yB": yB, "psiA": psiA,
            "psiB": psiB, "y_full": y_full, "psi_full": psi_full,
            "n": n, "quartile": quart, "df": df, "adj": adj, "k": k}


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def per_area_errors(fit: dict, ctx: dict) -> dict:
    """Per-area squared error and interval hits, averaged over both folds."""
    yA, yB = ctx["yA"], ctx["yB"]
    psiA, psiB = ctx["psiA"], ctx["psiB"]
    mA, mB = fit["fB"]["pred"], fit["fA"]["pred"]   # held-out predictions
    vA, vB = fit["fB"]["var"], fit["fA"]["var"]

    # Our score, per area: raw error minus the held-out sampling variance.
    sq = 0.5 * ((mA - yA) ** 2 + (mB - yB) ** 2)
    psi_bar = 0.5 * (psiA + psiB)
    err = sq - psi_bar

    bias = 0.5 * ((mA - yA) + (mB - yB))

    def hits(z):
        hA = np.abs(mA - yA) <= z * np.sqrt(np.maximum(vA, 0) + psiA)
        hB = np.abs(mB - yB) <= z * np.sqrt(np.maximum(vB, 0) + psiB)
        return 0.5 * (hA.astype(float) + hB.astype(float))

    def width(z):
        return 0.5 * (2 * z * np.sqrt(np.maximum(vA, 0) + psiA)
                      + 2 * z * np.sqrt(np.maximum(vB, 0) + psiB))

    return {"sq": sq, "err": err, "bias": bias,
            "hit90": hits(U.Z90), "hit95": hits(Z95),
            "w90": width(U.Z90), "w95": width(Z95),
            "model_var": 0.5 * (vA + vB)}


def comparison_table(ctx: dict) -> pd.DataFrame:
    """Overall and per-quartile performance for every model, plus direct."""
    rows = []
    quart = ctx["quartile"]

    # The direct estimator falls out of the same formula with no special case.
    direct = {"fA": {"pred": ctx["yA"], "var": ctx["psiA"],
                     "runtime_s": 0.0},
              "fB": {"pred": ctx["yB"], "var": ctx["psiB"],
                     "runtime_s": 0.0},
              "full": {"pred": ctx["y_full"], "var": ctx["psi_full"]},
              "rhat_max": np.nan, "runtime_s": 0.0}
    items = [("Direct estimate", direct)] + list(ctx["results"].items())

    for name, fit in items:
        e = per_area_errors(fit, ctx)
        var_red = 100 * (1 - np.mean(fit["full"]["var"])
                         / np.mean(ctx["psi_full"]))
        for subset, mask in [("all", np.ones(len(quart), bool))] + \
                [(q, quart == q) for q in ("Q1", "Q2", "Q3", "Q4")]:
            mse = float(np.mean(e["err"][mask]))
            rows.append({
                "model": name, "subset": subset,
                "n_areas": int(mask.sum()),
                "median_sample": float(np.median(ctx["n"][mask])),
                "mse_vs_truth": mse,
                "rmse_vs_truth": float(np.sqrt(max(mse, 0.0))),
                "bias": float(np.mean(e["bias"][mask])),
                "coverage_90": 100 * float(np.mean(e["hit90"][mask])),
                "coverage_95": 100 * float(np.mean(e["hit95"][mask])),
                "width_90": float(np.mean(e["w90"][mask])),
                "variance_reduction_pct": var_red,
                "rhat_max": fit["rhat_max"],
                "runtime_s": fit["runtime_s"],
            })
    return pd.DataFrame(rows)


def paired_table(ctx: dict, baseline: str) -> pd.DataFrame:
    """Paired per-area differences against the baseline, with intervals and
    Dong & Li's inconclusive threshold."""
    quart = ctx["quartile"]
    base = per_area_errors(ctx["results"][baseline], ctx)
    rows = []
    for name, fit in ctx["results"].items():
        if name == baseline:
            continue
        e = per_area_errors(fit, ctx)
        for subset, mask in [("all", np.ones(len(quart), bool))] + \
                [(q, quart == q) for q in ("Q1", "Q2", "Q3", "Q4")]:
            d = (e["err"] - base["err"])[mask]
            bs = scores.paired_bootstrap(d, seed=SEED)
            t_q = scores.threshold(ctx["psi_full"][mask],
                                   e["model_var"][mask],
                                   base["model_var"][mask])
            rows.append({
                "model": name, "baseline": baseline, "subset": subset,
                "mean_diff": bs["mean"], "lo90": bs["lo"], "hi90": bs["hi"],
                "p_alt_better": bs["p_better"],
                "threshold_tq": t_q,
                "beats_threshold": bool(abs(bs["mean"]) > t_q),
                "interval_excludes_zero": bool(bs["lo"] > 0 or bs["hi"] < 0),
            })
    return pd.DataFrame(rows)


def spatial_table(ctx: dict) -> pd.DataFrame:
    """Moran's I on each model's full-sample residuals."""
    lon = ctx["df"]["lon"].to_numpy()
    lat = ctx["df"]["lat"].to_numpy()
    rows = [{"series": "direct estimate",
             **M.moran_i(ctx["y_full"], lon, lat)}]
    for name, fit in ctx["results"].items():
        r = ctx["y_full"] - fit["full"]["pred"]
        rows.append({"series": f"{name} residual",
                     **M.moran_i(r, lon, lat)})
    return pd.DataFrame(rows)


def stress_table(ctx: dict) -> pd.DataFrame:
    """Large-sample areas, scored on a half sample against their full estimate.

    The plan's stress test. For areas in the top sample-size quartile, the
    half-sample estimate has roughly the sample size a typical area has
    overall, and the full-sample estimate is the closest thing to a truth that
    real data offers. It is not independent of the half it contains, which
    favours the direct estimator, so it is read as a floor on the models'
    advantage rather than a clean comparison.
    """
    quart = ctx["quartile"]
    mask = quart == "Q4"
    rows = []
    direct = {"fA": {"pred": ctx["yA"]}, "fB": {"pred": ctx["yB"]}}
    items = [("Direct estimate", direct)] + list(ctx["results"].items())
    for name, fit in items:
        mA = fit["fB"]["pred"] if "fB" in fit else fit["pred"]
        mB = fit["fA"]["pred"]
        sq = 0.5 * ((mA - ctx["y_full"]) ** 2 + (mB - ctx["y_full"]) ** 2)
        rows.append({
            "model": name,
            "n_areas": int(mask.sum()),
            "median_full_sample": float(np.median(ctx["n"][mask])),
            "median_half_sample": float(np.median(ctx["n"][mask] / 2)),
            "rmse_vs_full_sample": float(np.sqrt(np.mean(sq[mask]))),
        })
    return pd.DataFrame(rows)
