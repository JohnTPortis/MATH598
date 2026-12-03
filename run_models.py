#!/usr/bin/env python
"""Area-level models for the senior renter burden rate.

Four stages, all associational -- nothing here supports a causal reading:

  1. reliability  how much of the between-PUMA variation is real, with the
                  assumptions behind that figure and its sensitivity to them
  2. half-sample  two independent burden estimates per PUMA, from disjoint
                  halves of the households, so a shrinkage estimator can be
                  validated honestly
  3. models       Fay-Herriot fits, the Social Security adjustment sequence,
                  spatial diagnostics and the held-out comparison
  4. (reporting)  tables written to outputs/national/

Stage 2 re-reads the 953 MB national file and takes a few minutes; it is
skipped when its output exists unless --recompute is passed.

Run run_national.py and run_factors.py first: the direct estimates, their
margins of error and the covariates all come from those.
"""

from __future__ import annotations

import argparse
import logging
import sys

from src import config, correlate, models, national, reliability
from src.logging_setup import reset_filter_trail, setup_logging


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recompute", action="store_true",
                    help="rebuild the half-sample estimates from the PUMS file")
    args = ap.parse_args()

    config.ensure_dirs()
    setup_logging()
    reset_filter_trail()
    logger = logging.getLogger("models_run")

    for path, hint in [(national.PUMA_CSV, "run_national.py"),
                       (correlate.OUT_DIR / "puma_covariates.csv", "run_factors.py")]:
        if not path.exists():
            logger.error("%s is missing. Run %s first.", path, hint)
            return 1

    reliability.report(correlate.load())
    if args.recompute:
        models.half_sample_estimates(force=True)
    models.build()
    logger.info("Done. Tables are in %s", models.OUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
