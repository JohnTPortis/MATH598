"""Downloading and caching of every external input.

Nothing here requires an API key -- all sources are anonymous public HTTPS.
All downloads are cached under data/raw/ and reruns reuse the cache.
"""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

from . import config

log = logging.getLogger("download")

_TIMEOUT = 120
_CHUNK = 1 << 20


class DownloadError(RuntimeError):
    """Raised when a required file cannot be obtained. Never swallowed."""


@dataclass
class PumsSource:
    """Which PUMS vintage we actually ended up using, and where it landed."""
    vintage: str
    url: str
    csv_path: Path
    from_cache: bool


def _url_ok(url: str) -> bool:
    try:
        r = requests.head(url, timeout=30, allow_redirects=True)
    except requests.RequestException as exc:
        log.warning("HEAD %s failed: %s", url, exc)
        return False
    log.info("HEAD %s -> %s", url, r.status_code)
    return r.status_code == 200


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Download `url` to `dest`, reusing the cached copy unless `force`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        log.info("CACHED  %s (%.1f MB) -- not re-fetching",
                 dest.name, dest.stat().st_size / 1e6)
        return dest

    log.info("FETCH   %s", url)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=_TIMEOUT) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(chunk_size=_CHUNK):
                    fh.write(chunk)
    except requests.RequestException as exc:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"Failed to download {url}: {exc}") from exc

    tmp.replace(dest)
    log.info("SAVED   %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


def fetch_pums(force: bool = False) -> PumsSource:
    """Resolve, download, and unzip the Alabama PUMS housing file.

    Tries each candidate vintage in order and loudly logs which one was
    actually used. Falls back to an already-unzipped copy in the repo.
    """
    # An already-extracted copy shipped with the project short-circuits the
    # whole thing -- but only when we are not forcing a refresh.
    if config.PREEXISTING_PUMS_CSV.exists() and not force:
        vintage = _infer_vintage_from_dir(config.PREEXISTING_PUMS_CSV.parent)
        log.info("Using pre-existing extracted PUMS CSV at %s",
                 config.PREEXISTING_PUMS_CSV)
        log.info("VINTAGE USED: %s (from local extracted copy)", vintage)
        return PumsSource(vintage=vintage, url="(local copy)",
                          csv_path=config.PREEXISTING_PUMS_CSV, from_cache=True)

    for vintage, url in config.PUMS_URL_CANDIDATES:
        zip_path = config.RAW_DIR / f"csv_hal_{vintage.split()[0]}.zip"

        if zip_path.exists() and not force:
            log.info("Cached zip for %s already present", vintage)
        elif not _url_ok(url):
            log.warning("URL for %s did not resolve; trying next vintage", vintage)
            continue
        else:
            download_file(url, zip_path, force=force)

        extract_dir = config.RAW_DIR / f"csv_hal_{vintage.split()[0]}"
        csv_path = _extract_pums_csv(zip_path, extract_dir)
        log.info("VINTAGE USED: %s  (%s)", vintage, url)
        return PumsSource(vintage=vintage, url=url, csv_path=csv_path,
                          from_cache=False)

    raise DownloadError(
        "None of the candidate PUMS URLs resolved:\n  "
        + "\n  ".join(u for _, u in config.PUMS_URL_CANDIDATES)
        + "\nCheck network access or update PUMS_URL_CANDIDATES in config.py."
    )


def _extract_pums_csv(zip_path: Path, extract_dir: Path) -> Path:
    """Extract the psam_h*.csv member, reusing it if already extracted."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(extract_dir.glob("psam_h*.csv"))
    if existing:
        log.info("CACHED  extracted %s", existing[0].name)
        return existing[0]

    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not members:
            raise DownloadError(f"No CSV member inside {zip_path}")
        target = members[0]
        log.info("EXTRACT %s from %s", target, zip_path.name)
        zf.extract(target, extract_dir)
        # Also pull the README so the vintage is documented on disk.
        for name in zf.namelist():
            if name.lower().endswith(".pdf"):
                zf.extract(name, extract_dir)
    return extract_dir / target


def _infer_vintage_from_dir(directory: Path) -> str:
    """Read the vintage off the PUMS README filename, e.g. ACS2020_2024_...

    Falls back to the first configured candidate if no README is present.
    """
    for pdf in directory.glob("*.pdf"):
        stem = pdf.stem  # e.g. ACS2020_2024_PUMS_README
        if stem.upper().startswith("ACS"):
            digits = stem[3:].split("_")
            if len(digits) >= 2 and digits[0].isdigit() and digits[1].isdigit():
                start, end = int(digits[0]), int(digits[1])
                span = end - start + 1
                return f"{start}-{end} {span}-Year"
    log.warning("Could not infer vintage from README in %s; assuming %s",
                directory, config.PUMS_URL_CANDIDATES[0][0])
    return config.PUMS_URL_CANDIDATES[0][0] + " (assumed)"


def fetch_tract_to_puma(force: bool = False) -> Path:
    """Download the 2020 tract-to-2020-PUMA relationship file."""
    dest = config.RAW_DIR / "2020_Census_Tract_to_2020_PUMA.txt"
    return download_file(config.TRACT_TO_PUMA_URL, dest, force=force)


def fetch_shapefiles(force: bool = False) -> tuple[Path, Path]:
    """Obtain Alabama PUMA and US county boundaries.

    Fetched straight from the pinned TIGER/cartographic-boundary URLs. An
    earlier version also warmed a pygris cache first, but nothing ever read
    it -- geography.py loads only the files below -- so it was pure duplicate
    download. Pin the vintage in config.py rather than letting a helper
    library choose it.
    """
    puma_zip = config.SHAPEFILE_DIR / f"tl_2023_{config.STATE_FIPS}_puma20.zip"
    county_zip = config.SHAPEFILE_DIR / "cb_2023_us_county_500k.zip"

    download_file(config.PUMA_SHAPEFILE_URL, puma_zip, force=force)
    download_file(config.COUNTY_SHAPEFILE_URL, county_zip, force=force)
    return puma_zip, county_zip
