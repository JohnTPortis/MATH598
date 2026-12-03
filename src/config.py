"""Paths, URLs, and analysis constants.

Everything the pipeline needs to know about *where* data lives and *what*
the definitional thresholds are lives here, so no other module hardcodes a
URL or a magic number.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SHAPEFILE_DIR = RAW_DIR / "shapefiles"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"
LOG_DIR = OUTPUT_DIR / "logs"

ALL_DIRS = [DATA_DIR, RAW_DIR, SHAPEFILE_DIR, OUTPUT_DIR, TABLE_DIR,
            FIGURE_DIR, REPORT_DIR, LOG_DIR]

# A copy of the PUMS csv already unzipped by hand lives here in this repo.
# The downloader will use it rather than re-fetching if it is present.
PREEXISTING_PUMS_CSV = DATA_DIR / "csv_hal" / "psam_h01.csv"

# --------------------------------------------------------------------------
# Data sources
# --------------------------------------------------------------------------
STATE_NAME = "Alabama"
STATE_FIPS = "01"

# Tried in order. The first that returns HTTP 200 wins, and the vintage that
# was actually used is logged and carried into every output.
PUMS_URL_CANDIDATES = [
    ("2020-2024 5-Year",
     "https://www2.census.gov/programs-surveys/acs/data/pums/2024/5-Year/csv_hal.zip"),
    ("2019-2023 5-Year",
     "https://www2.census.gov/programs-surveys/acs/data/pums/2023/5-Year/csv_hal.zip"),
]

# Census tract-to-PUMA relationship file. Tract GEOIDs carry the county FIPS,
# so this yields an exact PUMA<->county crosswalk. Used in preference to
# MCDC Geocorr because Geocorr has no stable unauthenticated download URL;
# both are derived from the same Census geography.
TRACT_TO_PUMA_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/rel2020/"
    "2020_Census_Tract_to_2020_PUMA.txt"
)
CROSSWALK_PUMA_VINTAGE = "2020"

# TIGER/Line and cartographic-boundary files, pinned to an exact vintage
# so the geography can never drift underneath the crosswalk.
PUMA_SHAPEFILE_URL = (
    f"https://www2.census.gov/geo/tiger/TIGER2023/PUMA/tl_2023_{STATE_FIPS}_puma20.zip"
)
COUNTY_SHAPEFILE_URL = (
    "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_500k.zip"
)
SHAPEFILE_YEAR = 2023

# --------------------------------------------------------------------------
# Columns
# --------------------------------------------------------------------------
# Required. Absence of any of these is a hard failure.
REQUIRED_COLUMNS = [
    "SERIALNO", "PUMA", "ST", "TEN", "GRPIP", "GRNTP", "HINCP",
    "HHLDRAGEP", "HHT", "NP", "TYPEHUGQ", "WGTP", "ADJINC", "ADJHSG",
]

# Vintage drift: the 2020-2024 5-year file renamed ST to STATE. Canonical
# name -> alternates actually seen in the wild.
COLUMN_ALIASES = {
    "ST": ["ST", "STATE"],
}

REPLICATE_WEIGHTS = [f"WGTP{i}" for i in range(1, 81)]

# Allocation flags we specifically report an allocation rate for. Any that is
# missing from the vintage logs a warning instead of failing -- FHHLDRAGEP in
# particular does not exist in the housing file, because householder age is
# carried on the person record.
KEY_ALLOCATION_FLAGS = ["FTENP", "FGRNTP", "FHINCP", "FRNTP", "FHHLDRAGEP"]

# --------------------------------------------------------------------------
# Definitions
# --------------------------------------------------------------------------
TEN_RENTER = 3              # Rented
TEN_OWN_MORTGAGE = 1
TEN_OWN_FREE = 2
TEN_OCCUPIED_NO_RENT = 4    # Occupied without payment of rent

TYPEHUGQ_HOUSING_UNIT = 1   # 2 and 3 are institutional / non-institutional GQ

SENIOR_AGE_MIN = 65
BURDEN_THRESHOLD = 30       # GRPIP >= 30
SEVERE_BURDEN_THRESHOLD = 50  # GRPIP >= 50
GRPIP_TOPCODE = 101         # "101 percent or more" -- censored, not measured

# Rule-of-thumb floors for a direct (design-based) PUMA estimate. Not a
# modeling decision -- purely a plotting annotation to show which PUMAs
# motivate small area estimation later.
MIN_SAMPLE_RELIABLE = 100
MIN_SAMPLE_MARGINAL = 50

# --------------------------------------------------------------------------
# Output filenames
# --------------------------------------------------------------------------
CLEAN_PARQUET = TABLE_DIR / "senior_renter_households.parquet"
PUMA_SUMMARY_CSV = TABLE_DIR / "puma_summary.csv"
COUNTY_RESOLVABILITY_CSV = TABLE_DIR / "county_resolvability.csv"
PUMA_COUNTY_CROSSWALK_CSV = TABLE_DIR / "puma_county_crosswalk.csv"
STATEWIDE_AUDIT_CSV = TABLE_DIR / "statewide_missing_audit.csv"
SUMMARY_REPORT_TXT = REPORT_DIR / "summary_report.txt"


def ensure_dirs() -> None:
    """Create every directory the pipeline writes to."""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
