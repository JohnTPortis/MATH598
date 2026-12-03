#!/usr/bin/env python
"""Area characteristics that might predict senior renter cost burden.

Three stages, all descriptive -- no model is fitted anywhere:

  1. covariates  one streaming pass over the national housing file for
                 per-PUMA population, density, median income and median
                 householder age, computed over *all* households
  2. correlate   correlation of each against the senior burden rate, with
                 90% intervals and a correction for the burden rate's own
                 sampling noise
Stage 1 re-reads the 953 MB national zip and takes a couple of minutes; it is
skipped when its output already exists unless --recompute is passed. Stage 2 is
cheap and always runs.

Run run_national.py first: the burden estimates and their margins of error
come from its output.
"""

from __future__ import annotations

import argparse
import logging
import sys

from src import config, correlate, covariates, external, national, person
from src.logging_setup import reset_filter_trail, setup_logging


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recompute", action="store_true",
                    help="re-read the national PUMS file even if covariates exist")
    args = ap.parse_args()

    config.ensure_dirs()
    setup_logging()
    # The trail is module state; a second run in one process would
    # otherwise append to the first run's steps.
    reset_filter_trail()
    logger = logging.getLogger("factors")

    if not national.PUMA_CSV.exists():
        logger.error("%s is missing. Run run_national.py first -- the burden "
                     "estimates and their margins of error come from it.",
                     national.PUMA_CSV)
        return 1

    if covariates.PUMA_COVARIATES_CSV.exists() and not args.recompute:
        logger.info("Area covariates already built; pass --recompute to redo "
                    "the pass over the national file")
    else:
        covariates.build(national.NATIONAL_ZIP, logger)
    if external.EXTERNAL_CSV.exists() and not args.recompute:
        logger.info("External covariates already built; pass --recompute "
                    "to re-fetch the election and coastline sources")
    else:
        external.build()
    if person.PUMA_PERSON_CSV.exists() and not args.recompute:
        logger.info("Social Security measures already built; pass "
                    "--recompute to re-read the person file")
    else:
        person.build()
    correlate.build()

    logger.info("Done. Covariates and correlations are in outputs/national/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
