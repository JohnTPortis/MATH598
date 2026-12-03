"""One command reproduces the whole comparison.

    python -m methodcmp.run                 # everything
    python -m methodcmp.run --part a        # validation only
    python -m methodcmp.run --part b        # model comparison only
    python -m methodcmp.run --quick         # small subset pass first

Fixed seeds throughout, from `methodcmp.SEED`. Writes only to
`methodcmp/outputs/`; nothing under `src/` or `outputs/` is touched.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src import models as M

from . import (SEED, adjacency, data, decide, external_check,
               m3_trigger, make_report, parta, parta_kfold, partb,
               report, robustness, score_agreement)

log = logging.getLogger("methodcmp.run")
OUT = data.OUT


def _fmt(v):
    return f"{v:.3f}"


def run_part_a(df: pd.DataFrame, adj: dict, quick: bool) -> None:
    X, names = data.design_matrix(df, "core")
    reps = 20 if quick else 500
    kreps = 20 if quick else 300

    log.info("Part A: two-fold, both split rules")
    for balanced in (False, True):
        res, _ = parta.run(df, adj["Q"], X, n_reps=reps, seed=SEED,
                           balanced=balanced)
        tag = "balanced" if balanced else "hash"
        res.to_csv(OUT / f"parta_scores_{tag}.csv", index=False)
        parta.score_bias(res).to_csv(
            OUT / f"parta_levelbias_{tag}.csv", index=False)
        d = parta.difference_bias(res)
        d.to_csv(OUT / f"parta_diffbias_{tag}.csv", index=False)
        print(f"\n--- Part A, split rule = {tag} ---")
        print(d.groupby("score").agg(
            mean_abs_bias=("bias", lambda s: np.mean(np.abs(s))),
            pick_correct_pct=("pick_correct_pct", "mean"),
        ).to_string(float_format=_fmt))

    log.info("Part A: K-fold sensitivity")
    allk = []
    for K in ((2, 5) if quick else (2, 5, 10)):
        res = parta_kfold.run(df, adj["Q"], X, K=K, n_reps=kreps, seed=SEED)
        res.to_csv(OUT / f"parta_kfold_K{K}.csv", index=False)
        allk.append(parta_kfold.summarise(res))
    ks = pd.concat(allk)
    ks.to_csv(OUT / "parta_kfold_summary.csv", index=False)
    print("\n--- Part A, sensitivity to the number of folds ---")
    print(ks.groupby(["K", "score"]).agg(
        mean_abs_bias=("bias", lambda s: np.mean(np.abs(s))),
        pick_correct_pct=("pick_correct_pct", "mean"),
    ).to_string(float_format=_fmt))


ROBUST_CONFIGS = [("base", 2, "ssu"), ("strong_spatial", 2, "ssu"),
                  ("weighted", 2, "ssu"), ("clustered_icc10", 2, "ssu"),
                  ("clustered_icc30", 2, "ssu"), ("clustered_icc30", 2, "psu"),
                  ("clustered_icc30", 5, "psu"), ("independent", 2, "ssu")]


def run_robustness(df: pd.DataFrame, adj: dict, quick: bool) -> None:
    """Where does Part A's conclusion stop holding?"""
    X, _ = data.design_matrix(df, "core")
    reps = 8 if quick else 150
    out = [robustness.run_scenario(df, adj["Q"], X, scen, K=K, rule=rule,
                                   n_reps=reps, seed=SEED)
           for scen, K, rule in ROBUST_CONFIGS]
    raw = pd.concat(out)
    raw.to_csv(OUT / "robustness_raw.csv", index=False)
    summ = robustness.summarise(raw)
    summ.to_csv(OUT / "robustness_summary.csv", index=False)
    print("\n--- Part A robustness: where our score stops winning ---")
    print(summ.sort_values(["scenario", "rule", "K", "score"])
          .to_string(index=False, float_format=_fmt))


def run_part_b(df: pd.DataFrame, adj: dict, quick: bool,
               from_ctx: bool = False) -> None:
    """Fit every candidate and summarise.

    `from_ctx` resumes from the checkpoint written after the fits, so a bug in
    a downstream table can be fixed without repeating hours of sampling. It
    changes nothing about the fits or the decision rule -- the checkpoint holds
    the fitted draws themselves.
    """
    import pickle

    if from_ctx:
        with open(OUT / "partb_ctx.pkl", "rb") as fh:
            ctx = pickle.load(fh)
        log.info("Resumed %d fitted models from %s",
                 len(ctx["results"]), OUT / "partb_ctx.pkl")
    else:
        k = M.calibrate_psi(df.y0.to_numpy(), df.psi0.to_numpy(),
                            df.y1.to_numpy(), df.psi1.to_numpy())
        log.info("psi calibration factor k = %.4f", k)

        ctx = partb.run(df, adj, k=k, quick=quick)

        # The fits cost hours, so checkpoint before any summarising runs. A bug
        # in a table must not destroy the compute that fed it.
        with open(OUT / "partb_ctx.pkl", "wb") as fh:
            pickle.dump(ctx, fh)
        log.info("Checkpointed fitted models to %s", OUT / "partb_ctx.pkl")

    baseline = "M0  covariates+pooling+state+similarity"

    tab = partb.comparison_table(ctx)
    tab.to_csv(OUT / "partb_comparison.csv", index=False)
    pair = partb.paired_table(ctx, baseline)
    pair.to_csv(OUT / "partb_paired.csv", index=False)
    spat = partb.spatial_table(ctx)
    spat.to_csv(OUT / "partb_spatial.csv", index=False)
    stress = partb.stress_table(ctx)
    stress.to_csv(OUT / "partb_stress.csv", index=False)

    try:
        ext, agg = external_check.compare(ctx)
        ext.to_csv(OUT / "partb_external.csv", index=False)
        agg.to_csv(OUT / "partb_external_counties.csv", index=False)
    except Exception as exc:                            # noqa: BLE001
        log.error("External check failed: %s: %s", type(exc).__name__, exc)
        ext = None

    agree = score_agreement.table(ctx)
    agree.to_csv(OUT / "partb_score_agreement.csv", index=False)
    agree_summary = score_agreement.agreement(agree)
    pd.DataFrame([agree_summary]).to_csv(
        OUT / "partb_score_agreement_summary.csv", index=False)

    trig = m3_trigger.evaluate(ctx, spat)
    trig.to_csv(OUT / "partb_m3_trigger.csv", index=False)

    dec = decide.evaluate(tab, pair)
    dec.to_csv(OUT / "partb_decision.csv", index=False)

    pd.set_option("display.width", 250)
    print("\n--- Part B: overall ---")
    print(tab[tab.subset == "all"].drop(columns=["subset"])
          .to_string(index=False, float_format=_fmt))
    print("\n--- Part B: smallest sample-size quartile (Q1) ---")
    print(tab[tab.subset == "Q1"].drop(columns=["subset"])
          .to_string(index=False, float_format=_fmt))
    print("\n--- Part B: paired differences against M0 ---")
    print(pair.to_string(index=False, float_format=_fmt))
    print("\n--- Part B: residual spatial autocorrelation ---")
    print(spat.to_string(index=False, float_format=_fmt))
    print("\n--- Part B: stress test on large-sample areas ---")
    print(stress.to_string(index=False, float_format=_fmt))
    if ext is not None:
        print("\n--- Part B: external consistency check vs B25072 ---")
        print(ext.to_string(index=False, float_format=_fmt))
    print("\n--- Both scores on the real fits ---")
    print(agree.to_string(index=False, float_format=_fmt))
    for kk, vv in agree_summary.items():
        print(f"    {kk}: {vv}")
    print("\n--- M3 trigger ---")
    print(trig.to_string(index=False, float_format=_fmt))
    print("   ", m3_trigger.verdict(trig))
    print("\n--- Pre-registered decision rule ---")
    print(dec.to_string(index=False, float_format=_fmt))
    print("\nRECOMMENDATION:", decide.headline(dec))

    try:
        report.build_pdf(make_report.build())
    except Exception as exc:                            # noqa: BLE001
        log.error("Report build failed: %s: %s", type(exc).__name__, exc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["a", "b", "r", "all"], default="all")
    ap.add_argument("--quick", action="store_true",
                    help="small subset pass, for checking the machinery")
    ap.add_argument("--areas", type=int, default=0,
                    help="restrict to this many areas (quick passes only)")
    ap.add_argument("--from-ctx", action="store_true",
                    help="Part B only: resume from the post-fit checkpoint "
                         "instead of refitting")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    OUT.mkdir(parents=True, exist_ok=True)

    df = data.load_areas()
    if args.areas:
        df = data.toy_areas(df, args.areas, SEED)
        log.warning("Restricted to %d areas: the adjacency graph is then "
                    "not the real one, so spatial models are handicapped. "
                    "Machinery check only.", len(df))
    adj = adjacency.build(df[["state_fips", "PUMA"]])
    pd.DataFrame(adj["repairs"]).to_csv(
        OUT / "adjacency_repairs.csv", index=False)

    if args.part in ("a", "all"):
        run_part_a(df, adj, args.quick)
    if args.part in ("r", "all"):
        run_robustness(df, adj, args.quick)
    if args.part in ("b", "all"):
        run_part_b(df, adj, args.quick, from_ctx=args.from_ctx)
    log.info("Done. Outputs in %s", OUT)


if __name__ == "__main__":
    main()
