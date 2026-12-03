#!/usr/bin/env python
"""National extension: senior renter cost burden for all 50 states + DC.

    python run_national.py              # data + map, uses cached downloads
    python run_national.py --skip-map   # tables only
    python run_national.py --force-download

Same definitions as the Alabama pipeline. Every rate carries a replicate-
weight standard error, 90% MOE and reliability flag. The Alabama row --
estimates and SEs -- is checked against the verified Alabama pipeline's
output and the run fails loudly if they disagree, so run run_pipeline.py
first.
"""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from src import national
from src.logging_setup import reset_filter_trail, setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force-download", action="store_true",
                   help="re-fetch the national zip and state boundaries")
    p.add_argument("--skip-map", action="store_true",
                   help="write the tables but not the interactive map")
    return p.parse_args()


SENSITIVITY_COLS = [
    "n_unweighted", "n_measurable", "zero_income_n", "zero_paying_rent_n",
    "zero_income_pct", "zero_income_moe",
    "burden_rate_pct", "burden_moe", "burden_alt_pct", "burden_alt_moe",
    "burden_alt_diff_pts", "burden_alt_diff_moe",
    "severe_burden_rate_pct", "severe_moe", "severe_alt_pct", "severe_alt_moe",
    "severe_alt_diff_pts", "severe_alt_diff_moe",
]


def income_sensitivity(us, states, al_pumas) -> pd.DataFrame:
    """Primary vs alternative income treatment, side by side, for the US,
    every state, and every Alabama PUMA."""
    frames = [
        us.assign(level="US", geo_id="US", geo_name="United States"),
        states.assign(level="state", geo_id=states.state_fips, geo_name=states.state_name),
        al_pumas.assign(level="Alabama PUMA", geo_id=al_pumas.PUMA,
                        geo_name="Alabama PUMA " + al_pumas.PUMA),
    ]
    return pd.concat([f[["level", "geo_id", "geo_name"] + SENSITIVITY_COLS]
                      for f in frames], ignore_index=True)


def main() -> int:
    args = parse_args()
    log = setup_logging()
    reset_filter_trail()
    national.OUT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("#" * 78)
    log.info("National extension -- senior renter cost burden, 50 states + DC")
    log.info("Vintage: ACS PUMS %s. Rates carry replicate-weight 90%% MOEs.",
             national.NATIONAL_VINTAGE)
    log.info("#" * 78)

    log.info(">>> STAGE 1/4  download")
    zip_path, shp_path = national.fetch(force=args.force_download)
    names = national.load_state_names(shp_path)

    log.info(">>> STAGE 2/4  stream and filter the national housing file")
    target, funnel = national.load_target(zip_path, log)

    log.info(">>> STAGE 3/4  summarize and verify")
    states = national.state_summary(target, funnel, names)
    pumas = national.puma_summary(target, names)
    national.crosscheck_alabama(states)

    # The PUMA table must add back up to the state table exactly.
    recon = pumas.groupby("state_fips")[["n_unweighted", "wgt_households",
                                          "zero_income_n"]].sum()
    s = states.set_index("state_fips")[["n_unweighted", "wgt_households",
                                         "zero_income_n"]]
    if not recon.sort_index().equals(s.sort_index().astype(recon.dtypes.to_dict())):
        raise ValueError("PUMA table does not reconcile to the state table")
    log.info("PUMA table reconciles to state totals for all %d states", len(s))

    unexplained = int(states["unexplained_null_n"].sum())
    log.info("Null GRPIP not explained by HINCP <= 0, all states: %d", unexplained)

    us = national.us_summary(target)
    al_pumas = pumas[pumas.state_fips == "01"].sort_values("PUMA")
    sensitivity = income_sensitivity(us, states, al_pumas)

    states.to_csv(national.STATE_CSV, index=False)
    pumas.to_csv(national.PUMA_CSV, index=False)
    us.to_csv(national.EXTRA_OUTPUTS["us"], index=False)
    al_pumas.to_csv(national.EXTRA_OUTPUTS["alabama_pumas"], index=False)
    sensitivity.to_csv(national.EXTRA_OUTPUTS["sensitivity"], index=False)
    for path in [national.STATE_CSV, national.PUMA_CSV, *national.EXTRA_OUTPUTS.values()]:
        log.info("Wrote %s", path)

    for level, df in [("states", states), ("PUMAs", pumas), ("Alabama PUMAs", al_pumas)]:
        log.info("Burden-rate reliability, %s: %s", level,
                 df["burden_flag"].value_counts().to_dict())

    # Published county estimates for Alabama, and a check of their MOEs.
    from src import config, published
    names = pd.read_csv(config.COUNTY_RESOLVABILITY_CSV,
                        dtype={"county_fips": str}).set_index("county_fips").county_name
    pub = published.run(states, names)
    log.info("Alabama county (published) burden MOE: median +/- %.1f pts; flags %s",
             pub["al"].burden_moe_approx.median(), pub["al"].flag.value_counts().to_dict())

    if args.skip_map:
        log.info(">>> STAGE 4/4  map SKIPPED (--skip-map)")
    else:
        log.info(">>> STAGE 4/4  interactive map")
        from src import national_map
        national_map.build()

    u = us.iloc[0]
    log.info("US: %d sampled senior renter households, %.0f weighted; "
             "burden %.2f%% (+/- %.2f), severe %.2f%% (+/- %.2f), "
             "zero-income %.2f%% (+/- %.2f); burden counting zero-income as "
             "burdened %.2f%% (%+.2f pts)",
             u["n_unweighted"], u["wgt_households"], u["burden_rate_pct"],
             u["burden_moe"], u["severe_burden_rate_pct"], u["severe_moe"],
             u["zero_income_pct"], u["zero_income_moe"], u["burden_alt_pct"],
             u["burden_alt_diff_pts"])
    log.info("National run complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
