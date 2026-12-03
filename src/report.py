"""The plain-text summary report, printed to console and written to file."""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from . import config, crosswalk
from .audit import present_allocation_flags
from .logging_setup import get_filter_trail

log = logging.getLogger("report")

W = 78


def _rule(char: str = "=") -> str:
    return char * W


def _head(title: str) -> list[str]:
    return ["", _rule(), title, _rule()]


def _national_moe_note() -> list[str]:
    """Alabama's rate with its margin of error, read from the national run's
    output if it has been produced. Never hardcoded here."""
    path = config.OUTPUT_DIR / "national" / "state_summary.csv"
    if not path.exists():
        return ["  Run run_national.py to produce them; see docs/methods_note.md."]
    row = pd.read_csv(path, dtype={"state_fips": str})
    row = row.loc[row.state_fips == config.STATE_FIPS].iloc[0]
    return [f"  Alabama is {row.burden_rate_pct:.2f}% +/- {row.burden_moe:.2f} cost "
            f"burdened and {row.severe_burden_rate_pct:.2f}% +/- {row.severe_moe:.2f}",
            "  severely burdened. Per-PUMA figures with margins of error are in",
            "  outputs/national/alabama_puma_estimates.csv; method in",
            "  docs/methods_note.md."]


def build_report(*, vintage: str, source_url: str, n_file_records: int,
                 full_audit: pd.DataFrame, statewide: dict,
                 statewide_audit: pd.DataFrame, summary: pd.DataFrame,
                 county_class: pd.DataFrame, target: pd.DataFrame) -> str:
    """Assemble the whole report as one string."""
    L: list[str] = []

    L += [_rule("#")]
    L += ["ACS PUMS HOUSING COST BURDEN — ALABAMA SENIOR RENTER HOUSEHOLDS",
          "Alabama direct estimates and missing-data audit. No modeling, no "
          "small area", "estimation, no county-level estimates from microdata.",
          "Margins of error for these same rates are computed in the national "
          "run;", "see outputs/national/alabama_puma_estimates.csv and "
          "docs/methods_note.md."]
    L += [_rule("#")]
    L += [f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}"]

    # ---------------------------------------------------------------- vintage
    L += _head("1. DATA VINTAGE")
    L += [f"  PUMS vintage used         : {vintage}",
          f"  Source                    : {source_url}",
          f"  State                     : {config.STATE_NAME} "
          f"(FIPS {config.STATE_FIPS})",
          f"  PUMA vintage              : {config.CROSSWALK_PUMA_VINTAGE} "
          "Census PUMAs",
          f"  Crosswalk source          : {config.TRACT_TO_PUMA_URL}",
          f"  Boundary files            : TIGER/cartographic "
          f"{config.SHAPEFILE_YEAR}",
          "",
          "  The PUMA vintage was verified, not assumed: every PUMA code in",
          "  the PUMS file was matched against the Alabama PUMA set in the",
          f"  {config.CROSSWALK_PUMA_VINTAGE} crosswalk. A mismatch aborts the "
          "pipeline, because 2010",
          "  and 2020 PUMA definitions differ."]

    # ------------------------------------------------------------ filter trail
    L += _head("2. RECORD COUNTS AND FILTERING TRAIL")
    L += [f"  Total records in the Alabama housing file : {n_file_records:,}", ""]
    L += [f"  {'step':<26} {'before':>9} {'after':>9} {'dropped':>9} {'%':>7}",
          f"  {'-'*26} {'-'*9} {'-'*9} {'-'*9} {'-'*7}"]
    for s in get_filter_trail():
        L += [f"  {s['step']:<26} {s['rows_before']:>9,} {s['rows_after']:>9,} "
              f"{s['rows_dropped']:>9,} {s['pct_dropped']:>6.2f}%"]
    L += ["", "  Rule applied at each step:"]
    for s in get_filter_trail():
        L += [f"    {s['step']:<26} {s['rule']}"]

    # ------------------------------------------------------------ target pop
    L += _head("3. TARGET POPULATION")
    L += ["  Definition: TEN == 3 (renter) AND HHLDRAGEP >= 65 (senior) AND",
          "              TYPEHUGQ == 1 (housing unit, not group quarters)",
          "",
          f"  Unweighted sample records        : {statewide['n_unweighted']:,}",
          f"  Weighted households (WGTP)       : {statewide['wgt_households']:,.0f}",
          f"  With a measurable GRPIP          : {statewide['n_measurable']:,} "
          f"unweighted / {statewide['wgt_households_measurable']:,.0f} weighted",
          f"  Weighted households NOT measurable: "
          f"{statewide['wgt_households_dropped']:,.0f}",
          "",
          "  Burden estimates (weighted with WGTP, GRPIP-measurable only):",
          f"    Cost burdened     (GRPIP >= {config.BURDEN_THRESHOLD}) : "
          f"{statewide['burden_rate_pct']:>5.1f}%  "
          f"({statewide['wgt_burdened']:,.0f} households)",
          f"    Severely burdened (GRPIP >= {config.SEVERE_BURDEN_THRESHOLD}) : "
          f"{statewide['severe_burden_rate_pct']:>5.1f}%  "
          f"({statewide['wgt_severely_burdened']:,.0f} households)",
          f"    Median GRPIP                  : "
          f"{statewide['median_grpip']:>5.0f}%",
          "",
          "  Inflation-adjusted dollars (ADJHSG applied to GRNTP, ADJINC to "
          "HINCP):",
          f"    Median gross rent           : "
          f"${statewide['median_gross_rent_adj']:,.0f}",
          f"    Median household income     : "
          f"${statewide['median_hh_income_adj']:,.0f}",
          "",
          "  This report carries no standard errors. WGTP1-WGTP80 are retained",
          "  in the Parquet output, and the national run uses them to put a 90%",
          "  margin of error on each of these rates.", *_national_moe_note()]

    # --------------------------------------------------------------- audit
    L += _head("4. MISSING DATA AUDIT (STATEWIDE)")
    L += ["  Missingness is reported in five separate categories. It is NOT",
          "  collapsed into a single null count, because the categories mean",
          "  entirely different things and have different denominators.", ""]

    L += ["  Composition of the full Alabama housing file:"]
    for _, r in full_audit.iterrows():
        L += [f"    {r['category']:<52} {r['count']:>12,}  "
              f"{r['pct_of_file']:>7.2f}%"]
    L += [""]

    for cat, grp in statewide_audit.groupby("category", sort=False):
        L += [f"  {cat}"]
        for _, r in grp.iterrows():
            if pd.isna(r["count"]):
                L += [f"    {r['measure']:<52} {'--':>12}"]
                continue
            pct = f"{r['pct']:>7.2f}%" if pd.notna(r["pct"]) else "     --"
            L += [f"    {r['measure']:<52} {r['count']:>12,.0f}  {pct}"
                  f"  of {r['denominator_label']}"]
        L += [""]

    # The category-2 callout, stated plainly because it is easy to miss.
    n_cat2 = int(target["cat2_renter_nonpositive_income"].sum())
    w_cat2 = float(target.loc[target["cat2_renter_nonpositive_income"], "WGTP"].sum())
    n_t = len(target)
    L += [_rule("!")]
    L += ["  *** FLAG — CATEGORY 2 ***", ""]
    L += [f"  {n_cat2:,} senior renter households — {n_cat2 / n_t * 100:.2f}% of the "
          f"target population,",
          f"  {w_cat2:,.0f} weighted households — report zero or negative "
          "household income.",
          "  PUMS leaves GRPIP undefined for them, so they are dropped from",
          "  every burden rate above.", "",
          "  These are plausibly the most financially vulnerable households in",
          "  the population. Every burden rate in this report is computed on a",
          "  population that excludes them. Treat the rates as conditional on",
          "  positive household income, not as population-wide."]
    L += [_rule("!")]

    # Top-coding callout.
    n_top = statewide["n_topcoded"]
    L += ["", f"  Top-coding: {n_top:,} records ({n_top / statewide['n_measurable'] * 100:.2f}% of "
          f"measurable records,",
          f"  {statewide['wgt_topcoded']:,.0f} weighted households) carry GRPIP == 101, "
          "meaning '101",
          "  percent or more'. Their burden is censored, not measured. They are",
          "  counted as burdened and as severely burdened, but their true rent",
          "  share is unknown and has no upper bound in this data."]

    flags = present_allocation_flags(target)
    absent = [f for f in config.KEY_ALLOCATION_FLAGS if f not in target.columns]
    if absent:
        L += ["", f"  Allocation flags absent from this vintage: {', '.join(absent)}",
              "  (FHHLDRAGEP is expected to be absent: householder age comes from",
              "   the person record, so its allocation flag lives in the person",
              "   file, not the housing file.)"]
    L += ["", f"  Allocation flags available: {', '.join(flags) if flags else 'none'}"]

    # Allocation is the quietest of the five categories and, here, the largest.
    if flags:
        rates = {f: target[f"alloc_{f}"].mean() * 100 for f in flags}
        worst, worst_rate = max(rates.items(), key=lambda kv: kv[1])
        any_rate = target["cat4_any_allocated"].mean() * 100
        L += ["",
              f"  Allocation rates within the target population:"]
        for f, rate in sorted(rates.items(), key=lambda kv: -kv[1]):
            L += [f"    {f:<12} {rate:>6.1f}% allocated"]
        L += ["",
              f"  {any_rate:.1f}% of senior renter households have at least one key",
              f"  value imputed rather than reported. The highest single rate is",
              f"  {worst} at {worst_rate:.1f}%. Both GRPIP inputs -- rent and income --",
              "  carry substantial allocation, so a large share of the burden",
              "  ratios in this report are computed from at least one imputed",
              "  component. This does not make them wrong, but it is a real",
              "  source of uncertainty that the WGTP-weighted point estimates",
              "  above do not reflect."]

    n_cat5 = int(target["cat5_unexplained_null"].sum())
    L += [""]
    if n_cat5 == 0:
        L += ["  Category 5: 0 unexplained nulls. Every null GRPIP inside the",
              "  target population is accounted for by non-positive income."]
    else:
        L += [f"  Category 5: {n_cat5:,} unexplained null GRPIP values remain in the",
              "  target population. These are NOT explained by non-positive",
              "  income and require investigation before the burden rates are",
              "  trusted."]

    # ---------------------------------------------------------- per-PUMA
    L += _head("5. SAMPLE SIZE PER PUMA")
    L += ["  Sorted ascending. 'n' is the unweighted count of senior renter",
          "  households; 'weighted' uses WGTP.", ""]
    L += [f"  {'PUMA':<7} {'n':>6} {'measurable':>11} {'weighted':>11} "
          f"{'burden%':>8} {'severe%':>8}  adequacy",
          f"  {'-'*7} {'-'*6} {'-'*11} {'-'*11} {'-'*8} {'-'*8}  {'-'*22}"]
    for _, r in summary.sort_values("n_unweighted").iterrows():
        L += [f"  {r['PUMA']:<7} {r['n_unweighted']:>6,} "
              f"{r['n_measurable']:>11,} {r['wgt_households']:>11,.0f} "
              f"{r['burden_rate_pct']:>7.1f}% {r['severe_burden_rate_pct']:>7.1f}%"
              f"  {r['sample_adequacy']}"]

    n_below = int((summary["n_unweighted"] < config.MIN_SAMPLE_RELIABLE).sum())
    n_below_50 = int((summary["n_unweighted"] < config.MIN_SAMPLE_MARGINAL).sum())
    L += ["",
          f"  {n_below} of {len(summary)} PUMAs have fewer than "
          f"{config.MIN_SAMPLE_RELIABLE} sample households.",
          f"  {n_below_50} of {len(summary)} have fewer than "
          f"{config.MIN_SAMPLE_MARGINAL}.",
          "  These are conventional rules of thumb for direct (design-based)",
          "  estimates, not model output. They are reported here to show which",
          "  areas will need borrowed strength."]

    # ---------------------------------------------------------- geography
    counts = crosswalk.resolvability_counts(county_class)
    L += _head("6. GEOGRAPHY — THE CORE LIMITATION")
    L += ["  PUMS identifies PUMAs and never counties. A PUMA has a minimum",
          "  population of about 100,000 and is built from whole counties or",
          "  whole pieces of a single county, so the county-to-PUMA mapping is",
          "  many-to-many.", "",
          f"  Alabama counties                             : "
          f"{counts['total_counties']:>3}",
          f"  Alabama PUMAs                                : "
          f"{summary['PUMA'].nunique():>3}", "",
          "  RESOLVABLE",
          f"    1:1 with a PUMA                            : "
          f"{counts['resolvable_1to1']:>3}",
          f"    Subdivided into several PUMAs entirely     : "
          f"{counts['subdivided']:>3}",
          "      within the county (aggregate back up)",
          "",
          "  NOT RESOLVABLE",
          f"    Sharing one PUMA with other counties       : "
          f"{counts['shared']:>3}",
          f"    Several PUMAs, at least one of them shared : "
          f"{counts['mixed']:>3}",
          ""]
    L += [_rule("!")]
    L += ["  *** THE CENTRAL FINDING ***", "",
          f"  {counts['not_resolvable']} of {counts['total_counties']} Alabama "
          "counties CANNOT be individually resolved from",
          "  PUMS microdata. They share a PUMA with at least one other county,",
          "  and PUMS carries no sub-PUMA geography, so no amount of filtering",
          "  or reweighting separates them.", "",
          f"  Only {counts['resolvable_1to1'] + counts['subdivided']} counties "
          "are directly resolvable "
          f"({counts['resolvable_1to1']} map 1:1 to a PUMA;",
          f"  {counts['subdivided']} are subdivided into several PUMAs entirely "
          "within the county,",
          "  which can be aggregated back up).", "",
          "  This is a structural property of the data, not a sample size",
          "  problem, and it is the motivation for small area estimation.",
          "  This pipeline deliberately does not attempt county estimates."]
    L += [_rule("!")]

    L += ["", "  Counties sharing a PUMA (not separately resolvable):"]
    shared = county_class[county_class["resolvability"].isin(
        [crosswalk.SHARED, crosswalk.MIXED])]
    for puma, grp in _by_puma(shared):
        names = ", ".join(sorted(grp))
        L += [f"    PUMA {puma}: {names}"]

    L += ["", "  Counties that are their own PUMA (1:1, directly resolvable):"]
    one_to_one = county_class[county_class["resolvability"] == crosswalk.RESOLVABLE]
    for _, r in one_to_one.iterrows():
        L += [f"    {_name(r):<28} PUMA {r['pumas']}"]

    L += ["", "  Counties subdivided into several PUMAs (finer than county):"]
    sub = county_class[county_class["resolvability"] == crosswalk.SUBDIVIDED]
    for _, r in sub.iterrows():
        L += [f"    {_name(r):<28} {r['n_pumas']} PUMAs: {r['pumas']}"]

    # ---------------------------------------------------------- outputs
    L += _head("7. OUTPUT FILES")
    L += [f"  {config.CLEAN_PARQUET.relative_to(config.PROJECT_ROOT)}",
          "      one row per senior renter household, with burden flags,",
          "      geography, and WGTP1-WGTP80 retained",
          f"  {config.PUMA_SUMMARY_CSV.relative_to(config.PROJECT_ROOT)}",
          "      per-PUMA sample counts, weighted estimates, burden rates,",
          "      and every missing-data category",
          f"  {config.STATEWIDE_AUDIT_CSV.relative_to(config.PROJECT_ROOT)}",
          "      the statewide audit in section 4, as a table",
          f"  {config.COUNTY_RESOLVABILITY_CSV.relative_to(config.PROJECT_ROOT)}",
          "      per-county resolvability classification",
          f"  {config.PUMA_COUNTY_CROSSWALK_CSV.relative_to(config.PROJECT_ROOT)}",
          "      the county-PUMA crosswalk itself",
          f"  {config.FIGURE_DIR.relative_to(config.PROJECT_ROOT)}/",
          "      five figures as PNG plus interactive HTML twins; open",
          "      index.html to browse them",
          f"  {config.SUMMARY_REPORT_TXT.relative_to(config.PROJECT_ROOT)}",
          "      this report"]

    L += ["", _rule("#"), "END OF REPORT", _rule("#"), ""]
    return "\n".join(L)


def _name(row) -> str:
    """County name, falling back to FIPS. NaN is truthy, so test it explicitly."""
    name = row.get("county_name")
    if name is None or pd.isna(name):
        return str(row["county_fips"])
    return str(name)


def _by_puma(shared: pd.DataFrame):
    """Group shared counties by the PUMA they share, for readable output."""
    pairs: dict[str, list[str]] = {}
    for _, r in shared.iterrows():
        for p in str(r["pumas"]).split(";"):
            pairs.setdefault(p, []).append(_name(r))
    return sorted((p, names) for p, names in pairs.items() if len(names) > 1)


def write_report(text: str) -> None:
    config.SUMMARY_REPORT_TXT.parent.mkdir(parents=True, exist_ok=True)
    config.SUMMARY_REPORT_TXT.write_text(text)
    log.info("Wrote %s", config.SUMMARY_REPORT_TXT)
    print(text)
