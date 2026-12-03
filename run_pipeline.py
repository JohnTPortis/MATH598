#!/usr/bin/env python
"""Orchestrates the whole pipeline: download -> clean -> audit -> analyze
-> report.

    python run_pipeline.py                 # normal run, uses cached downloads
    python run_pipeline.py --force-download
"""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from src import (analyze, audit, clean, config, crosswalk, download,
                 geography, report)
from src.logging_setup import reset_filter_trail, setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force-download", action="store_true",
                   help="re-fetch every cached input")
    p.add_argument("--verbose", action="store_true", help="debug logging")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    log = setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    config.ensure_dirs()
    # The trail is module-global, so a second run in the same process (e.g. a
    # notebook) would otherwise append to the first run's steps.
    reset_filter_trail()

    log.info("#" * 78)
    log.info("ACS PUMS housing cost burden — Alabama senior renter households")
    log.info("Exploratory audit. No modeling, no SAE, no variance.")
    log.info("#" * 78)

    # ---------------------------------------------------------------- 1. download
    log.info(">>> STAGE 1/6  download")
    pums = download.fetch_pums(force=args.force_download)
    tract_file = download.fetch_tract_to_puma(force=args.force_download)
    puma_zip, county_zip = download.fetch_shapefiles(force=args.force_download)

    # ---------------------------------------------------------------- 2. clean
    log.info(">>> STAGE 2/6  clean")
    full, _ = clean.load_pums(pums.csv_path)
    full = clean.add_derived_columns(full)
    n_file_records = len(full)

    # ---------------------------------------------------------------- 3. geography
    log.info(">>> STAGE 3/6  geography and crosswalk")
    pums_pumas = set(full["PUMA"].unique())
    xwalk = crosswalk.build_crosswalk(tract_file, pums_pumas)
    puma_geo = crosswalk.summarize_pumas(xwalk)

    county_gdf = geography.load_county_boundaries(county_zip)
    puma_gdf = geography.load_puma_boundaries(puma_zip)
    county_class = crosswalk.classify_counties(
        xwalk, county_gdf[["county_fips", "county_name"]])

    # ---------------------------------------------------------------- 4. filter + audit
    log.info(">>> STAGE 4/6  filter to target population and audit missingness")
    target = clean.filter_to_target(full, log)
    target = clean.attach_geography(target, puma_geo)
    target = audit.audit_target_population(target)

    full_audit = audit.audit_full_file(full)
    statewide_audit = audit.statewide_audit_table(full, target)

    # ---------------------------------------------------------------- 5. analyze
    log.info(">>> STAGE 5/6  analyze")
    summary = analyze.puma_summary(target, puma_geo)
    statewide = analyze.statewide_estimates(target)
    out_table = analyze.build_output_table(target)

    out_table.to_parquet(config.CLEAN_PARQUET, index=False)
    log.info("Wrote %s (%d rows)", config.CLEAN_PARQUET, len(out_table))
    summary.to_csv(config.PUMA_SUMMARY_CSV, index=False)
    log.info("Wrote %s", config.PUMA_SUMMARY_CSV)
    statewide_audit.to_csv(config.STATEWIDE_AUDIT_CSV, index=False)
    log.info("Wrote %s", config.STATEWIDE_AUDIT_CSV)
    county_class.to_csv(config.COUNTY_RESOLVABILITY_CSV, index=False)
    log.info("Wrote %s", config.COUNTY_RESOLVABILITY_CSV)
    xwalk.to_csv(config.PUMA_COUNTY_CROSSWALK_CSV, index=False)
    log.info("Wrote %s", config.PUMA_COUNTY_CROSSWALK_CSV)

    # ---------------------------------------------------------------- report
    text = report.build_report(
        vintage=pums.vintage, source_url=pums.url,
        n_file_records=n_file_records, full_audit=full_audit,
        statewide=statewide, statewide_audit=statewide_audit,
        summary=summary, county_class=county_class, target=target,
    )
    report.write_report(text)

    log.info("Pipeline complete.")
    return 0


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    sys.exit(main())
