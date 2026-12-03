"""Interactive state map, with a PUMA drill-down, for the national extension.

The top-level map is state by state. Selecting a state (on the map, in the
table, or with "Find a state") opens a second map of that state's PUMAs with
its own sortable table.

All geometry is projected and simplified here in Python and embedded as plain
SVG paths, so the page loads no library and needs no network: it behaves the
same opened from the repo or shared as a link.

    python -m src.national_map          # rebuild from outputs/national/*.csv
"""

from __future__ import annotations

import json
import logging
import math

import pandas as pd
import shapely
from shapely import affinity

from . import config, national
from .download import download_file
from .geography import _read_zipped_shapefile

log = logging.getLogger("national_map")

MAP_HTML = national.OUT_DIR / "state_map.html"
MAP_FRAGMENT = national.OUT_DIR / "state_map.fragment.html"

VIEW_W = 960          # state map, SVG user units; height follows the geometry
PAD = 8
SIMPLIFY_M = 1_500    # metres, applied after projection
ALASKA_SCALE = 0.35   # the conventional inset scale for Alaska
HAWAII_CRS = ("+proj=aea +lat_1=8 +lat_2=18 +lat_0=13 +lon_0=-157 "
              "+x_0=0 +y_0=0 +datum=NAD83 +units=m +no_defs")

# Each state's PUMAs are drawn in their own frame, longest side PUMA_BOX
# units, so a small state's PUMAs get the same precision as a large state's.
PUMA_DIR = config.SHAPEFILE_DIR / "puma"
PUMA_URL = "https://www2.census.gov/geo/tiger/TIGER2023/PUMA/tl_2023_{}_puma20.zip"
PUMA_BOX = 1000
PUMA_SIMPLIFY_FRAC = 1 / 1800   # tolerance as a share of the state's extent


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def _projected_states():
    """Lower 48 + DC in Conus Albers; Alaska and Hawaii as scaled insets."""
    gdf = _read_zipped_shapefile(national.STATE_SHAPEFILE)
    gdf = gdf[~gdf.STATEFP.isin(national.EXCLUDED_STATE_FIPS)]

    lower = gdf[~gdf.STUSPS.isin(["AK", "HI"])].to_crs("EPSG:5070")
    # Simplify the lower 48 as one coverage so shared borders stay shared.
    lower = lower.copy()
    lower["geometry"] = shapely.coverage_simplify(lower.geometry.values, SIMPLIFY_M)
    ak = gdf[gdf.STUSPS == "AK"].to_crs("EPSG:3338")
    hi = gdf[gdf.STUSPS == "HI"].to_crs(HAWAII_CRS)

    lx0, ly0, lx1, ly1 = lower.total_bounds
    width = lx1 - lx0

    # Alaska: shrink, then park in the lower-left corner under the West Coast.
    ak = ak.copy()
    ax0, ay0, _, _ = ak.total_bounds
    ak["geometry"] = ak.geometry.apply(
        lambda g: affinity.scale(g, ALASKA_SCALE, ALASKA_SCALE, origin=(ax0, ay0)))
    ak_x0, ak_y0, _, _ = ak.total_bounds
    ak["geometry"] = ak.geometry.apply(
        lambda g: affinity.translate(g, lx0 - ak_x0 + 0.01 * width,
                                     ly0 - ak_y0 - 0.02 * width))

    # Hawaii: true scale, to Alaska's right and wholly below the southernmost
    # continental point -- placed level with Texas it reads as Texan islands.
    hi = hi.copy()
    hx0, _, _, hy1 = hi.total_bounds
    _, _, ak_right, _ = ak.total_bounds
    hi["geometry"] = hi.geometry.apply(
        lambda g: affinity.translate(g, ak_right - hx0 + 0.04 * width,
                                     (ly0 - 0.01 * width) - hy1))

    # Once the insets are moved, no single CRS describes the layout -- it is a
    # drawing, not a map projection -- so drop the CRS before combining.
    parts = [p.set_crs(None, allow_override=True) for p in (lower, ak, hi)]
    out = pd.concat(parts, ignore_index=True)
    # Alaska and Hawaii have no neighbours on the map, so plain simplification
    # is safe for them; the lower 48 were coverage-simplified above.
    alone = out.index[-2:]
    out.loc[alone, "geometry"] = out.loc[alone, "geometry"].apply(
        lambda g: g.simplify(SIMPLIFY_M, preserve_topology=True) or g)
    return out


def _svg_path(geom, fx, fy) -> str:
    if geom is None or geom.is_empty:
        return ""
    polys = [geom] if geom.geom_type == "Polygon" else [
        g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]
    parts = []
    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            pts = [f"{fx(x):.1f},{fy(y):.1f}" for x, y in ring.coords]
            if len(pts) >= 3:
                parts.append("M" + "L".join(pts) + "Z")
    return "".join(parts)


def state_shapes() -> tuple[list[dict], float]:
    """SVG path data for every state, plus the viewBox height."""
    gdf = _projected_states()
    x0, y0, x1, y1 = gdf.total_bounds
    s = (VIEW_W - 2 * PAD) / (x1 - x0)
    view_h = (y1 - y0) * s + 2 * PAD

    def fx(x):
        return (x - x0) * s + PAD

    def fy(y):
        return (y1 - y) * s + PAD   # SVG y grows downward

    shapes = []
    for _, row in gdf.iterrows():
        cx, cy = row.geometry.centroid.coords[0]
        bx0, by0, bx1, by1 = row.geometry.bounds
        shapes.append({
            "fips": row.STATEFP,
            "d": _svg_path(row.geometry, fx, fy),
            "cx": round(fx(cx), 1),
            "cy": round(fy(cy), 1),
            # Tiny states (DC) get an enlarged hit target on the page.
            "tiny": bool(max((bx1 - bx0) * s, (by1 - by0) * s) < 6),
        })
    shapes.sort(key=lambda r: r["fips"])
    return shapes, round(view_h, 1)


def _state_crs(fips: str) -> str:
    return {"02": "EPSG:3338", "15": HAWAII_CRS}.get(fips, "EPSG:5070")


def puma_shapes(fips_list: list[str]) -> dict[str, dict]:
    """Per state: its own drawing frame and one SVG path per PUMA."""
    out = {}
    for fips in fips_list:
        path = download_file(PUMA_URL.format(fips), PUMA_DIR / f"tl_2023_{fips}_puma20.zip")
        gdf = _read_zipped_shapefile(path).to_crs(_state_crs(fips))
        x0, y0, x1, y1 = gdf.total_bounds
        extent = max(x1 - x0, y1 - y0)
        tol = extent * PUMA_SIMPLIFY_FRAC
        s = (PUMA_BOX - 2 * 4) / extent

        def fx(x, x0=x0, s=s):
            return (x - x0) * s + 4

        def fy(y, y1=y1, s=s):
            return (y1 - y) * s + 4

        # Simplify the state's PUMAs together as one coverage, so neighbours
        # keep identical shared edges. Simplifying each PUMA on its own left
        # visible white slivers along borders once the map was zoomed in.
        simplified = shapely.coverage_simplify(gdf.geometry.values, tol)
        items = []
        for row, geom in zip(gdf.itertuples(), simplified):
            d = _svg_path(geom, fx, fy) or _svg_path(row.geometry, fx, fy)
            name = str(row.NAMELSAD20)
            items.append({"c": str(row.PUMACE20).zfill(5),
                          "nm": name[:-5] if name.endswith(" PUMA") else name,
                          "d": d})
        out[fips] = {"w": round((x1 - x0) * s + 8, 1), "h": round((y1 - y0) * s + 8, 1),
                     "list": items}
    return out


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
CSS = r"""
:root{
  --plane:#f2f1ee; --surface:#fcfcfb; --raised:#ffffff;
  --ink:#15171c; --ink-soft:#4c4b47; --muted:#7d7b75;
  --rule:#e1e0d9; --rule-soft:#eae9e3;
  --accent:#2a78d6; --flag:#c2481c; --focus:#c2481c;
  --map-stroke:#fcfcfb; --ring:#15171c; --shadow:0 6px 24px rgba(21,23,28,.10);
  /* The validated single-hue ramp, light to dark: low values recede toward
     the surface, high values carry the ink. */
  --r0:#cde2fb; --r1:#9ec5f4; --r2:#6da7ec; --r3:#3987e5;
  --r4:#256abf; --r5:#184f95; --r6:#0d366b;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --plane:#101011; --surface:#1a1a19; --raised:#232322;
    --ink:#f4f3ef; --ink-soft:#c3c2b7; --muted:#8f8d86;
    --rule:#2c2c2a; --rule-soft:#232322;
    --accent:#6da7ec; --flag:#eb6834; --focus:#eb6834;
    --map-stroke:#1a1a19; --ring:#f4f3ef; --shadow:0 6px 24px rgba(0,0,0,.45);
    /* Reversed on the dark ground so higher values read brighter. */
    --r0:#0d366b; --r1:#184f95; --r2:#256abf; --r3:#3987e5;
    --r4:#6da7ec; --r5:#9ec5f4; --r6:#cde2fb;
  }
}
:root[data-theme="dark"]{
  --plane:#101011; --surface:#1a1a19; --raised:#232322;
  --ink:#f4f3ef; --ink-soft:#c3c2b7; --muted:#8f8d86;
  --rule:#2c2c2a; --rule-soft:#232322;
  --accent:#6da7ec; --flag:#eb6834; --focus:#eb6834;
  --map-stroke:#1a1a19; --ring:#f4f3ef; --shadow:0 6px 24px rgba(0,0,0,.45);
  --r0:#0d366b; --r1:#184f95; --r2:#256abf; --r3:#3987e5;
  --r4:#6da7ec; --r5:#9ec5f4; --r6:#cde2fb;
}

*{box-sizing:border-box}
body{margin:0; background:var(--plane); color:var(--ink);
  font-family:Spectral,"Iowan Old Style",Georgia,serif; font-size:17px; line-height:1.6;
  -webkit-font-smoothing:antialiased}
.mono,.eyebrow,.stat .v,.tb,.seg button,table,.tip,.panel .num,.legend,.hint,figcaption,code{
  font-family:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace}
.page{max-width:1200px; margin:0 auto; padding:0 1.5rem 5rem}
.col{max-width:68ch}

header{padding:4rem 0 0}
.eyebrow{font-size:.7rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); margin:0 0 .75rem}
h1{font-size:clamp(2rem,4.6vw,3rem); font-weight:600; line-height:1.1; letter-spacing:-.02em;
  text-wrap:balance; margin:0 0 1rem}
.standfirst{font-size:1.15rem; color:var(--ink-soft); margin:0; text-wrap:pretty}

.stats{display:grid; grid-template-columns:repeat(3,1fr); gap:1px; background:var(--rule);
  border:1px solid var(--rule); margin:2.25rem 0 0}
.stat{background:var(--surface); padding:1.2rem 1.25rem}
.stat .v{display:block; font-size:clamp(1.5rem,2.6vw,1.95rem); font-weight:500; line-height:1.05;
  letter-spacing:-.02em; white-space:nowrap; margin-bottom:.45rem}
.stat .k{display:block; font-size:.9rem; color:var(--ink-soft); line-height:1.4}
.stat.accent .v{color:var(--accent)}
@media (max-width:720px){.stats{grid-template-columns:1fr}}

/* ---- toolbar ---- */
.tb{display:flex; flex-wrap:wrap; align-items:center; gap:.75rem 1.25rem; margin:2.5rem 0 1rem; font-size:.8rem}
.seg{display:inline-flex; border:1px solid var(--rule); background:var(--surface)}
.seg button{appearance:none; border:0; background:transparent; color:var(--ink-soft);
  font-size:.78rem; padding:.55rem .9rem; cursor:pointer}
.seg button + button{border-left:1px solid var(--rule)}
.seg button[aria-checked="true"]{background:var(--ink); color:var(--surface)}
.seg button:not([aria-checked="true"]):hover{color:var(--ink); background:var(--rule-soft)}
.find{display:flex; align-items:center; gap:.5rem; color:var(--muted)}
select{font:inherit; font-size:.8rem; color:var(--ink); background:var(--surface);
  border:1px solid var(--rule); padding:.45rem .5rem; border-radius:0}
button:focus-visible,select:focus-visible,.map .st:focus-visible,th button:focus-visible,tr:focus-visible{
  outline:2px solid var(--focus); outline-offset:2px}

/* ---- map + panel ---- */
.stage{display:grid; grid-template-columns:minmax(0,1fr) 290px; gap:1rem; align-items:start}
@media (max-width:900px){.stage{grid-template-columns:1fr}}
.card{background:var(--surface); border:1px solid var(--rule)}
.mapwrap{position:relative; overflow:hidden}
.map{display:block; width:100%; height:auto; cursor:default; user-select:none; -webkit-user-select:none}
.map.zoomed{cursor:grab}
.map.panning{cursor:grabbing}
.map .st{stroke:var(--map-stroke); stroke-width:.8; vector-effect:non-scaling-stroke; transition:opacity .15s}
.map .st:focus{outline:none}
.map .ring{fill:none; pointer-events:none; vector-effect:non-scaling-stroke}
.map .ring.hover{stroke:var(--ring); stroke-width:1.5}
.map .ring.sel{stroke:var(--ring); stroke-width:2.75}
/* Bottom-right is open ocean below Florida; top-right would cover New England. */
.zoom{position:absolute; bottom:.75rem; right:.75rem; display:flex; flex-direction:column;
  border:1px solid var(--rule); background:var(--surface); box-shadow:var(--shadow)}
.zoom button{appearance:none; border:0; background:transparent; color:var(--ink);
  width:2.1rem; height:2.1rem; font:500 1.05rem/1 "IBM Plex Mono",monospace; cursor:pointer}
.zoom button + button{border-top:1px solid var(--rule)}
.zoom button:hover{background:var(--rule-soft)}
.zoom button:disabled{color:var(--muted); cursor:default; background:transparent}
.hint{position:absolute; left:.85rem; top:.8rem; font-size:.68rem; color:var(--muted);
  background:color-mix(in srgb,var(--surface) 88%,transparent); padding:.2rem .4rem; pointer-events:none}

.tip{position:absolute; z-index:5; pointer-events:none; min-width:11rem; background:var(--raised);
  border:1px solid var(--rule); box-shadow:var(--shadow); padding:.6rem .75rem; font-size:.75rem;
  color:var(--ink-soft); line-height:1.45}
.tip .nm{font-family:Spectral,Georgia,serif; font-size:.98rem; font-weight:600; color:var(--ink); margin-bottom:.15rem}
.tip .big{font-size:1.35rem; font-weight:500; color:var(--ink); letter-spacing:-.01em}
.tip[hidden]{display:none}

.legend{display:grid; grid-template-columns:auto 1fr auto; align-items:center; gap:.4rem .75rem;
  padding:.85rem 1rem .9rem; border-top:1px solid var(--rule); font-size:.72rem; color:var(--muted)}
.legend .bar{position:relative; height:10px}
.legend .us{position:absolute; top:-5px; width:2px; height:20px; background:var(--ink); transform:translateX(-1px)}
.legend .uslab{position:absolute; top:17px; transform:translateX(-50%); white-space:nowrap; color:var(--ink-soft)}
.legend .cap{grid-column:1/-1; margin-top:1.1rem}

.panel{padding:1.25rem 1.2rem}
.panel .who{display:flex; justify-content:space-between; align-items:baseline; gap:.5rem}
.panel h2{font-size:1.35rem; font-weight:600; margin:0; line-height:1.2; text-wrap:balance}
.panel .abbr{font-family:"IBM Plex Mono",monospace; font-size:.75rem; color:var(--muted)}
.panel .num{display:block; font-size:2.3rem; font-weight:500; letter-spacing:-.02em; line-height:1; margin:.9rem 0 .35rem; color:var(--accent)}
.panel .lede{font-size:.92rem; color:var(--ink-soft); margin:0 0 .35rem}
.panel .cmp{font-family:"IBM Plex Mono",monospace; font-size:.72rem; color:var(--muted); margin:0}
.panel dl{margin:1.1rem 0 0; display:grid; grid-template-columns:1fr auto; gap:.35rem .75rem; font-size:.85rem}
.panel dt{color:var(--ink-soft)}
.panel dd{margin:0; font-family:"IBM Plex Mono",monospace; font-variant-numeric:tabular-nums; text-align:right; color:var(--ink)}
.panel dt.on,.panel dd.on{font-weight:600; color:var(--ink)}
.panel .sub{grid-column:1/-1; font-family:"IBM Plex Mono",monospace; font-size:.66rem; letter-spacing:.12em;
  text-transform:uppercase; color:var(--muted); border-top:1px solid var(--rule); padding-top:.75rem; margin-top:.4rem}
.panel .acts{display:flex; gap:.5rem; margin-top:1.1rem}
.panel .acts button{appearance:none; font:500 .72rem "IBM Plex Mono",monospace; color:var(--ink);
  background:transparent; border:1px solid var(--rule); padding:.45rem .65rem; cursor:pointer}
.panel .acts button:hover{background:var(--rule-soft)}
.panel .prompt{font-size:.85rem; color:var(--muted); margin:1rem 0 0; border-top:1px solid var(--rule); padding-top:.85rem}

/* ---- table ---- */
section{margin-top:4rem}
h3{font-size:1.4rem; font-weight:600; letter-spacing:-.01em; margin:0 0 .5rem; text-wrap:balance}
p{margin:0 0 1rem; text-wrap:pretty}
.tw{overflow-x:auto; border:1px solid var(--rule); background:var(--surface); margin-top:1.25rem}
table{border-collapse:collapse; width:100%; font-size:.8rem}
th,td{padding:.5rem .8rem; text-align:right; border-bottom:1px solid var(--rule-soft); white-space:nowrap;
  font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
th{padding:0; font-weight:500}
th button{appearance:none; width:100%; border:0; background:transparent; color:var(--muted); font:inherit;
  font-size:.66rem; letter-spacing:.08em; text-transform:uppercase; padding:.65rem .8rem; cursor:pointer; text-align:inherit}
th button:hover{color:var(--ink)}
th[aria-sort] button{color:var(--ink)}
th button .ar{display:inline-block; width:.8em}
td.name{font-family:Spectral,Georgia,serif; font-size:.95rem; color:var(--ink)}
td.name .ab{font-family:"IBM Plex Mono",monospace; font-size:.68rem; color:var(--muted); margin-left:.35rem}
td.on,th.on{background:color-mix(in srgb,var(--accent) 7%,transparent)}
tbody tr{cursor:pointer}
tbody tr:hover td{background:var(--rule-soft)}
tbody tr.sel td{box-shadow:inset 0 -1px 0 var(--ink), inset 0 1px 0 var(--ink)}
tbody tr:last-child td{border-bottom:0}
.dag{color:var(--flag)}

.notes{display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:1.5rem 2.5rem; margin-top:1.25rem}
@media (max-width:760px){.notes{grid-template-columns:1fr}}
.notes h4{font-family:"IBM Plex Mono",monospace; font-size:.7rem; font-weight:500; letter-spacing:.12em;
  text-transform:uppercase; color:var(--muted); margin:0 0 .5rem}
.notes p{font-size:.95rem; color:var(--ink-soft)}
code{font-size:.84em; background:var(--surface); border:1px solid var(--rule); padding:.05em .35em}
footer{margin-top:4rem; padding-top:1.25rem; border-top:1px solid var(--rule);
  font-family:"IBM Plex Mono",monospace; font-size:.72rem; color:var(--muted)}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}

/* ---- panel: drill-down call to action ---- */
.panel .acts button.primary{background:var(--ink); color:var(--surface); border-color:var(--ink)}
.panel .acts button.primary:hover{background:var(--ink-soft); border-color:var(--ink-soft)}
.panel .acts{flex-wrap:wrap}

/* ---- PUMA drill-down ---- */
#drill{margin-top:2.5rem; scroll-margin-top:1rem}
.drillhead{display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:1rem 2rem; margin-bottom:1rem}
.drillhead h3{font-size:clamp(1.45rem,2.6vw,1.9rem); margin:0}
.drillhead .sub{font-size:.95rem; color:var(--ink-soft); margin:.4rem 0 0; max-width:70ch}
.drillhead button{appearance:none; font:500 .75rem "IBM Plex Mono",monospace; color:var(--ink);
  background:var(--surface); border:1px solid var(--rule); padding:.55rem .8rem; cursor:pointer; white-space:nowrap}
.drillhead button:hover{background:var(--rule-soft)}
.pmap{display:block; width:100%; height:clamp(340px,60vh,620px)}
.map .pu{stroke:var(--map-stroke); stroke-width:.6; vector-effect:non-scaling-stroke}
.readout{min-height:2.6rem; padding:.7rem 1rem; border-bottom:1px solid var(--rule);
  font-family:"IBM Plex Mono",monospace; font-size:.75rem; color:var(--muted); line-height:1.5}
.readout b{font-family:Spectral,Georgia,serif; font-size:.95rem; font-weight:600; color:var(--ink)}
.readout .v{color:var(--ink); font-size:.85rem}
.ptw{max-height:520px; overflow:auto; border:1px solid var(--rule); background:var(--surface); margin-top:1rem}
.ptw table{font-size:.78rem}
.ptw thead th{position:sticky; top:0; z-index:1; background:var(--surface); box-shadow:inset 0 -1px 0 var(--rule)}
.ptw td.name{white-space:normal; min-width:16rem; max-width:32rem; line-height:1.35}
.ptw td.name .ab{display:block; margin:.1rem 0 0}
.ptw tbody tr.hov td{background:var(--rule-soft)}
.small{color:var(--flag)}

/* ---- uncertainty ---- */
:root{--hatch:rgba(21,23,28,.55); --ok:#4c4b47; --warn:#9a6a00}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--hatch:rgba(244,243,239,.6); --ok:#c3c2b7; --warn:#eda100}}
:root[data-theme="dark"]{--hatch:rgba(244,243,239,.6); --ok:#c3c2b7; --warn:#eda100}
.map .hatch path,.map .hatch circle{pointer-events:none}
#shatch path,#shatch circle{fill:url(#hatch-s)}
#phatch path{fill:url(#hatch-p)}
.hatchpat line{stroke:var(--hatch); stroke-width:1.1}
.pmv{font-size:.82em; color:var(--muted); font-weight:400; white-space:nowrap}
.rel{display:inline-block; font-family:"IBM Plex Mono",monospace; font-size:.66rem; letter-spacing:.02em;
  padding:.05rem .4rem; border:1px solid currentColor; border-radius:2px; white-space:nowrap; line-height:1.5}
.rel.r0{color:var(--ok); border-color:var(--rule)}
.rel.r1{color:var(--warn)}
.rel.r2{color:var(--flag)}
td.imp,dd.imp{color:var(--muted)}
.panel .moe{font-family:"IBM Plex Mono",monospace; font-size:.72rem; color:var(--muted); margin:.1rem 0 .5rem;
  display:flex; flex-wrap:wrap; gap:.4rem; align-items:center}
.stat .pmv{font-size:.55em}
#dflags{font-family:"IBM Plex Mono",monospace; font-size:.75rem; color:var(--muted); margin:.6rem 0 0;
  display:flex; flex-wrap:wrap; gap:.35rem; align-items:center}
"""

JS = r"""(() => {
const D = JSON.parse(document.getElementById('d').textContent);
const NS = 'http://www.w3.org/2000/svg';
const M = {
  burden: {long:'Cost burden (30%+)', verb:'cost burdened', desc:'with positive income paying 30% or more of it in rent', moe:'bm', flag:'bf'},
  severe: {long:'Severe burden (50%+)', verb:'severely burdened', desc:'with positive income paying 50% or more of it in rent', moe:'sm', flag:'sf'},
  zero:   {long:'Zero-income share (weighted)', verb:'with zero or negative income',
           desc:'reporting income of $0 or less, and so left out of both burden rates', moe:'zm', flag:'zf'},
};
const COLS = [{k:'name', label:'State'}, {k:'burden', label:'Cost burden'}, {k:'severe', label:'Severe burden'},
              {k:'zero', label:'Zero income'}, {k:'rel', label:'Reliability'}, {k:'n', label:'Sampled'},
              {k:'w', label:'Represented'}];
const PCOLS = [{k:'nm', label:'PUMA'}, {k:'burden', label:'Cost burden'}, {k:'severe', label:'Severe burden'},
               {k:'zero', label:'Zero income'}, {k:'rel', label:'Reliability'}, {k:'n', label:'Sampled'}];

const $ = s => document.querySelector(s);
const reduce = matchMedia('(prefers-reduced-motion: reduce)');
const pct = v => (v === null || v === undefined) ? '—' : v.toFixed(1) + '%';
const int = v => Math.round(v).toLocaleString('en-US');
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const FLAGS = ['reliable', 'use with caution', 'imprecise'];
const flagOf = (o, k) => o[M[k].flag];
const pm = (o, k) => (o[k] === null || o[k] === undefined) ? '—'
  : o[k] === 0 ? `0.0% <span class="pmv" title="Replicate SEs are not valid at zero">±n/a</span>`
  : `${o[k].toFixed(1)}% <span class="pmv">±${o[M[k].moe].toFixed(1)}</span>`;
const chip = code => `<span class="rel r${code}">${FLAGS[code]}</span>`;
const signed = v => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(1);
const byName = Object.keys(D.states).sort((a, b) => D.states[a].name.localeCompare(D.states[b].name));

let measure = 'burden';
let selected = null, hovered = null, sort = {k:'burden', dir:-1};
let drillFips = null, pSel = null, pHover = null, psort = {k:'burden', dir:-1};

/* ---------- colour ---------- */
const hex = h => [0, 2, 4].map(i => parseInt(h.trim().replace('#', '').slice(i, i + 2), 16));
function ramp() {
  const cs = getComputedStyle(document.documentElement);
  return [0, 1, 2, 3, 4, 5, 6].map(i => hex(cs.getPropertyValue('--r' + i)));
}
function mix(t, stops) {
  t = Math.max(0, Math.min(1, t));
  const p = t * (stops.length - 1), i = Math.min(Math.floor(p), stops.length - 2), u = p - i;
  return 'rgb(' + stops[i].map((c, k) => Math.round(c + (stops[i + 1][k] - c) * u)).join(',') + ')';
}
const gradient = stops => 'linear-gradient(to right,' +
  stops.map((c, i) => `rgb(${c}) ${(i / (stops.length - 1) * 100).toFixed(1)}%`).join(',') + ')';

/* ---------- tooltip ---------- */
function showTip(tip, wrap, html, cx, cy) {
  tip.innerHTML = html;
  tip.hidden = false;
  const r = wrap.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
  let x = cx - r.left + 14, y = cy - r.top + 14;
  if (x + tw > r.width - 6) x = cx - r.left - tw - 14;
  if (y + th > r.height - 6) y = cy - r.top - th - 14;
  tip.style.left = Math.max(6, x) + 'px';
  tip.style.top = Math.max(6, y) + 'px';
}

/* ---------- one pan/zoom controller, shared by both maps ---------- */
function panZoom(svg, W, H, maxZoom, ids, onChange, onPanStart) {
  let vb = {x: 0, y: 0, w: W, h: H}, anim = 0, drag = null, suppress = false;
  const zin = $(ids[0]), zout = $(ids[1]), zreset = $(ids[2]);
  const clamp = v => {
    const w = Math.min(W, Math.max(W / maxZoom, v.w)), h = w * H / W;
    return {x: Math.min(Math.max(v.x, 0), W - w), y: Math.min(Math.max(v.y, 0), H - h), w, h};
  };
  function set(v) {
    vb = clamp(v);
    svg.setAttribute('viewBox', `${vb.x.toFixed(2)} ${vb.y.toFixed(2)} ${vb.w.toFixed(2)} ${vb.h.toFixed(2)}`);
    const zoomed = vb.w < W * 0.999;
    svg.classList.toggle('zoomed', zoomed);
    svg.style.touchAction = zoomed ? 'none' : 'pan-y';
    zin.disabled = vb.w <= (W / maxZoom) * 1.001;
    zout.disabled = !zoomed;
    zreset.disabled = !zoomed;
    onChange();
  }
  function animate(t) {
    t = clamp(t);
    cancelAnimationFrame(anim);
    if (reduce.matches) { set(t); return; }
    const from = {...vb}, t0 = performance.now();
    // Progress comes from performance.now(), not rAF's frame timestamp: that
    // timestamp can predate t0, which gave negative progress and a backwards
    // first step, and in some browsers left the zoom stuck at its start.
    const step = () => {
      const k = Math.max(0, Math.min(1, (performance.now() - t0) / 280)), e = 1 - Math.pow(1 - k, 3);
      set({x: from.x + (t.x - from.x) * e, y: from.y + (t.y - from.y) * e, w: from.w + (t.w - from.w) * e});
      if (k < 1) anim = requestAnimationFrame(step);
    };
    anim = requestAnimationFrame(step);
  }
  function toSvg(cx, cy) {
    const p = svg.createSVGPoint();
    p.x = cx; p.y = cy;
    return p.matrixTransform(svg.getScreenCTM().inverse());
  }
  function zoomBy(f, cx, cy, animated = true) {
    if (cx === undefined) { cx = vb.x + vb.w / 2; cy = vb.y + vb.h / 2; }
    const w = Math.min(W, Math.max(W / maxZoom, vb.w / f)), k = vb.w / w;
    const t = {x: cx - (cx - vb.x) / k, y: cy - (cy - vb.y) / k, w};
    animated ? animate(t) : set(t);
  }
  function fit(b) {
    const pad = Math.max(b.width, b.height) * 0.35 + W * 0.012;
    const w = Math.min(W, Math.max(b.width + 2 * pad, (b.height + 2 * pad) * W / H, W / maxZoom));
    animate({x: b.x + b.width / 2 - w / 2, y: b.y + b.height / 2 - (w * H / W) / 2, w});
  }
  zin.addEventListener('click', () => zoomBy(1.6));
  zout.addEventListener('click', () => zoomBy(1 / 1.6));
  zreset.addEventListener('click', () => animate({x: 0, y: 0, w: W}));
  // Trackpad pinch arrives as a ctrl-modified wheel event. A plain scroll is
  // left alone so the page still scrolls past the map.
  svg.addEventListener('wheel', e => {
    if (!(e.ctrlKey || e.metaKey)) return;
    e.preventDefault();
    const p = toSvg(e.clientX, e.clientY);
    zoomBy(Math.exp(-e.deltaY * 0.012), p.x, p.y, false);
  }, {passive: false});
  svg.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    suppress = false;
    drag = {x: e.clientX, y: e.clientY, vb: {...vb}, s: svg.getScreenCTM().a, moved: false};
  });
  window.addEventListener('pointermove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved) {
      if (Math.hypot(dx, dy) < 4 || drag.vb.w >= W * 0.999) return;
      drag.moved = true;
      svg.classList.add('panning');
      cancelAnimationFrame(anim);
      onPanStart();
    }
    set({x: drag.vb.x - dx / drag.s, y: drag.vb.y - dy / drag.s, w: drag.vb.w});
  });
  const end = () => {
    if (!drag) return;
    suppress = drag.moved;
    svg.classList.remove('panning');
    drag = null;
  };
  window.addEventListener('pointerup', end);
  window.addEventListener('pointercancel', end);
  return {
    get vb() { return vb; },
    resize(w, h) { W = w; H = h; cancelAnimationFrame(anim); set({x: 0, y: 0, w: W}); },
    set, fit, reset: () => animate({x: 0, y: 0, w: W}),
    panning: () => !!(drag && drag.moved),
    takeClick() { const s = suppress; suppress = false; return s; },
  };
}

/* =================== STATE MAP =================== */
const svg = $('#map'), gStates = $('#states'), gRings = $('#rings'), tip = $('#tip'), wrap = $('#swrap');
const nodes = {};
for (const s of [...D.shapes].sort((a, b) => a.tiny - b.tiny)) {
  const el = document.createElementNS(NS, s.tiny ? 'circle' : 'path');
  if (s.tiny) { el.setAttribute('cx', s.cx); el.setAttribute('cy', s.cy); }
  else el.setAttribute('d', s.d);
  el.setAttribute('class', 'st');
  el.setAttribute('tabindex', '0');
  el.setAttribute('role', 'button');
  el.dataset.f = s.fips;
  gStates.appendChild(el);
  nodes[s.fips] = {el, s};
}
const ringHover = document.createElementNS(NS, 'path'), ringSel = document.createElementNS(NS, 'path');
ringHover.setAttribute('class', 'ring hover');
ringSel.setAttribute('class', 'ring sel');
gRings.append(ringHover, ringSel);

const sz = panZoom(svg, D.viewW, D.viewH, 12, ['#zin', '#zout', '#zreset'],
                   () => rings(), () => { tip.hidden = true; setHover(null); });
const tinyR = () => Math.max(2.2, 7 * sz.vb.w / D.viewW);
function ringD(f) {
  if (!f) return '';
  const {s} = nodes[f];
  if (!s.tiny) return s.d;
  const r = tinyR();
  return `M${s.cx - r},${s.cy}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`;
}
function rings() {
  ringHover.setAttribute('d', hovered && hovered !== selected ? ringD(hovered) : '');
  ringSel.setAttribute('d', ringD(selected));
  for (const f in nodes) if (nodes[f].s.tiny) nodes[f].el.setAttribute('r', tinyR());
}
const setHover = f => { hovered = f; rings(); };

function paintStates() {
  const stops = ramp();
  let lo = null, hi = null;
  for (const f of byName) {
    const v = D.states[f][measure];
    if (lo === null || v < D.states[lo][measure]) lo = f;
    if (hi === null || v > D.states[hi][measure]) hi = f;
  }
  const a = D.states[lo][measure], b = D.states[hi][measure], span = (b - a) || 1;
  for (const f in nodes) {
    const v = D.states[f][measure];
    nodes[f].el.style.fill = mix((v - a) / span, stops);
    nodes[f].el.setAttribute('aria-label', `${D.states[f].name}: ${pct(v)} ${M[measure].verb}, plus or minus ${D.states[f][M[measure].moe].toFixed(1)} points, ${FLAGS[flagOf(D.states[f], measure)]}. Opens its PUMA breakdown.`);
  }
  hatch($('#shatch'), byName.filter(f => flagOf(D.states[f], measure) === 2).map(f => nodes[f].s), tinyR());
  $('#lgbar').style.background = gradient(stops);
  $('#lglo').textContent = `${pct(a)} ${D.states[lo].abbr}`;
  $('#lghi').textContent = `${pct(b)} ${D.states[hi].abbr}`;
  const at = ((D.us[measure] - a) / span * 100).toFixed(2) + '%';
  $('#lgus').style.left = at;
  $('#lguslab').style.left = at;
  $('#lguslab').textContent = `US ${pct(D.us[measure])}`;
  $('#lgcap').textContent = `${M[measure].long}. Shading runs from the lowest state to the highest, not from 0 to 100%. ` + `Hatching marks an imprecise estimate (90% margin of error over 10 points, or CV over 30%).`;
}

// Overlay a hatch on imprecise areas so the flag is visible on the map itself.
function hatch(group, shapes, r) {
  group.replaceChildren();
  for (const s of shapes) {
    const el = document.createElementNS(NS, s.tiny ? 'circle' : 'path');
    if (s.tiny) { el.setAttribute('cx', s.cx); el.setAttribute('cy', s.cy); el.setAttribute('r', r); }
    else el.setAttribute('d', s.d);
    group.appendChild(el);
  }
}
const stateTip = f => {
  const st = D.states[f];
  return `<div class="nm">${esc(st.name)}</div><div class="big">${pm(st, measure)}</div>` +
    `<div>${M[measure].verb} · ± is the 90% margin of error</div>` +
    `<div style="margin-top:.3rem">${int(st.n)} sampled households · ${chip(flagOf(st, measure))}</div>` +
    `<div style="margin-top:.3rem;color:var(--accent)">Click for its ${D.pumas[f].list.length} PUMAs</div>`;
};
gStates.addEventListener('pointermove', e => {
  if (sz.panning() || e.pointerType === 'touch') return;
  const el = e.target.closest('.st');
  if (!el) return;
  if (hovered !== el.dataset.f) setHover(el.dataset.f);
  showTip(tip, wrap, stateTip(el.dataset.f), e.clientX, e.clientY);
});
gStates.addEventListener('pointerleave', () => { setHover(null); tip.hidden = true; });
gStates.addEventListener('click', e => {
  if (sz.takeClick()) return;
  const el = e.target.closest('.st');
  if (el) select(el.dataset.f);
});
gStates.addEventListener('dblclick', e => {
  const el = e.target.closest('.st');
  if (el) { select(el.dataset.f); sz.fit(nodes[el.dataset.f].el.getBBox()); }
});
gStates.addEventListener('keydown', e => {
  const el = e.target.closest('.st');
  if (el && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); select(el.dataset.f); }
});
gStates.addEventListener('focusin', e => {
  const el = e.target.closest('.st');
  if (!el) return;
  setHover(el.dataset.f);
  const b = el.getBoundingClientRect();
  showTip(tip, wrap, stateTip(el.dataset.f), b.left + b.width / 2, b.top + b.height / 2);
});
gStates.addEventListener('focusout', () => { setHover(null); tip.hidden = true; });

/* ---------- state panel ---------- */
const rank = f => 1 + byName.filter(g => D.states[g][measure] > D.states[f][measure]).length;
function rankRange(f) {
  const iv = o => [o[measure] - o[M[measure].moe], o[measure] + o[M[measure].moe]];
  const [lo, hi] = iv(D.states[f]);
  let above = 0, below = 0;
  for (const g of byName) {
    if (g === f) continue;
    const [glo, ghi] = iv(D.states[g]);
    if (glo > hi) above++;
    else if (ghi < lo) below++;
  }
  return [1 + above, byName.length - below];
}
const measureRows = o => Object.keys(M).map(k => {
  const cls = [k === measure ? 'on' : '', flagOf(o, k) === 2 ? 'imp' : ''].join(' ').trim();
  const at = cls ? ` class="${cls}"` : '';
  return `<dt${at}>${M[k].long}</dt><dd${at}>${pm(o, k)}</dd>`;
}).join('');
// The income-treatment sensitivity: nonpositive-income renters counted as burdened.
const sensRows = o =>
  `<dl><dt class="sub">If zero-income renters counted as burdened</dt>` +
  `<dt>Cost burden</dt><dd>${pct(o.ba)} <span class="pmv">(${signed(o.bd)} ±${o.bdm.toFixed(1)})</span></dd>` +
  `<dt>Severe burden</dt><dd>${pct(o.sa)} <span class="pmv">(${signed(o.sd)} ±${o.sdm.toFixed(1)})</span></dd></dl>`;
const moeLine = o => {
  const m = o[M[measure].moe], lo = Math.max(0, o[measure] - m), hi = Math.min(100, o[measure] + m);
  return `<p class="moe">90% interval ${lo.toFixed(1)}–${hi.toFixed(1)}% (±${m.toFixed(1)} pts) · ` +
         `${chip(flagOf(o, measure))}</p>`;
};
function renderPanel() {
  const p = $('#panel');
  if (!selected) {
    p.innerHTML =
      `<div class="who"><h2>United States</h2><span class="abbr">50 states + DC</span></div>` +
      `<span class="num">${pct(D.us[measure])}</span>` + moeLine(D.us) +
      `<p class="lede">of senior renter households ${M[measure].desc}</p>` +
      `<dl>${measureRows(D.us)}</dl>` + sensRows(D.us) +
      `<dl><dt class="sub">Sample</dt><dt>Sampled households</dt><dd>${int(D.us.n)}</dd>` +
      `<dt>Households represented</dt><dd>${int(D.us.w)}</dd></dl>` +
      `<p class="prompt">Select a state on the map, in the table, or from "Find a state" to see its figures and its PUMA breakdown.</p>`;
    return;
  }
  const st = D.states[selected], diff = st[measure] - D.us[measure], np = D.pumas[selected].list.length;
  p.innerHTML =
    `<div class="who"><h2>${esc(st.name)}</h2><span class="abbr">${st.abbr}</span></div>` +
    `<span class="num">${pct(st[measure])}</span>` + moeLine(st) +
    `<p class="lede">of senior renter households ${M[measure].desc}</p>` +
    `<p class="cmp">Rank ${rank(selected)} of 51 (1 = highest), but anywhere from ` +
    `${rankRange(selected)[0]} to ${rankRange(selected)[1]} once margins of error are counted · ` +
    `${Math.abs(diff).toFixed(1)} pts ${diff >= 0 ? 'above' : 'below'} the US ${pct(D.us[measure])}</p>` +
    `<dl>${measureRows(st)}</dl>` +
    `<dl><dt class="sub">Sample</dt>` +
    `<dt>Sampled households</dt><dd>${int(st.n)}</dd>` +
    `<dt>Households represented</dt><dd>${int(st.w)}</dd>` +
    `<dt>With a burden ratio</dt><dd>${int(st.nm)}</dd>` +
    `<dt>Zero or negative income</dt><dd>${int(st.zero_n)}</dd>` +
    `<dt>Top-coded at 101%</dt><dd>${int(st.top_n)}</dd></dl>` +
    sensRows(st) +
    `<div class="acts"><button type="button" class="primary" data-act="pumas">See its ${np} PUMAs ↓</button>` +
    `<button type="button" data-act="zoom">Zoom to ${st.abbr}</button>` +
    `<button type="button" data-act="clear">Show US</button></div>`;
}
$('#panel').addEventListener('click', e => {
  const b = e.target.closest('button[data-act]');
  if (!b) return;
  if (b.dataset.act === 'pumas') scrollToDrill();
  else if (b.dataset.act === 'zoom') sz.fit(nodes[selected].el.getBBox());
  else { select(null); sz.reset(); }
});

/* ---------- state table ---------- */
function sortedBy(keys, get, s) {
  return [...keys].sort((a, b) => {
    const A = get(a), B = get(b);
    const va = s.k === 'rel' ? flagOf(A, measure) : A[s.k], vb = s.k === 'rel' ? flagOf(B, measure) : B[s.k];
    return (typeof va === 'string' ? va.localeCompare(vb) : va - vb) * s.dir;
  });
}
function headRow(cols, s) {
  return '<tr>' + cols.map(c => {
    const on = s.k === c.k;
    const aria = on ? ` aria-sort="${s.dir < 0 ? 'descending' : 'ascending'}"` : '';
    const cls = c.k === measure ? ' class="on"' : '';
    return `<th${cls}${aria}><button type="button" data-k="${c.k}">${c.label}` +
           `<span class="ar">${on ? (s.dir < 0 ? '↓' : '↑') : ''}</span></button></th>`;
  }).join('') + '</tr>';
}
const cell = (k, o) => {
  const cls = [k === measure ? 'on' : '', flagOf(o, k) === 2 ? 'imp' : ''].join(' ').trim();
  return `<td${cls ? ` class="${cls}"` : ''}>${pm(o, k)}</td>`;
};
const relCell = o => `<td>${chip(flagOf(o, measure))}</td>`;
function renderTable() {
  $('#thead').innerHTML = headRow(COLS, sort);
  $('#tbody').innerHTML = sortedBy(byName, f => D.states[f], sort).map(f => {
    const s = D.states[f];
    return `<tr data-f="${f}" tabindex="0"><td class="name">${esc(s.name)}<span class="ab">${s.abbr}</span></td>` +
      cell('burden', s) + cell('severe', s) + cell('zero', s) + relCell(s) +
      `<td>${int(s.n)}</td><td>${int(s.w)}</td></tr>`;
  }).join('');
  $('#tfoot').innerHTML = `<tr><td class="name">United States</td>` +
    cell('burden', D.us) + cell('severe', D.us) + cell('zero', D.us) + relCell(D.us) +
    `<td>${int(D.us.n)}</td><td>${int(D.us.w)}</td></tr>`;
  markRows();
}
const markRows = () => document.querySelectorAll('#tbody tr')
  .forEach(tr => tr.classList.toggle('sel', tr.dataset.f === selected));
function sortClick(e, which) {
  const b = e.target.closest('button');
  if (!b) return;
  const k = b.dataset.k, cur = which === 'p' ? psort : sort;
  const next = cur.k === k ? {k, dir: -cur.dir} : {k, dir: (k === 'name' || k === 'nm') ? 1 : -1};
  if (which === 'p') { psort = next; renderPTable(); $(`#pthead button[data-k="${k}"]`).focus(); }
  else { sort = next; renderTable(); $(`#thead button[data-k="${k}"]`).focus(); }
}
$('#thead').addEventListener('click', e => sortClick(e, 's'));
const pickState = tr => select(tr.dataset.f, {zoom: true, scroll: true});
$('#tbody').addEventListener('click', e => { const tr = e.target.closest('tr'); if (tr) pickState(tr); });
$('#tbody').addEventListener('keydown', e => {
  const tr = e.target.closest('tr');
  if (tr && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); pickState(tr); }
});

/* =================== PUMA DRILL-DOWN =================== */
const pSvg = $('#pmap'), gP = $('#pumas'), gPR = $('#prings'), ptip = $('#ptip'), pwrap = $('#pwrap');
let pNodes = {};
const pRingHover = document.createElementNS(NS, 'path'), pRingSel = document.createElementNS(NS, 'path');
pRingHover.setAttribute('class', 'ring hover');
pRingSel.setAttribute('class', 'ring sel');
gPR.append(pRingHover, pRingSel);
const pz = panZoom(pSvg, 1000, 1000, 40, ['#pzin', '#pzout', '#pzreset'],
                   () => {}, () => { ptip.hidden = true; setPHover(null); });
function prings() {
  pRingHover.setAttribute('d', pHover && pHover !== pSel && pNodes[pHover] ? pNodes[pHover].p.d : '');
  pRingSel.setAttribute('d', pSel && pNodes[pSel] ? pNodes[pSel].p.d : '');
}
function setPHover(c) {
  pHover = c;
  prings();
  document.querySelectorAll('#ptbody tr').forEach(tr => tr.classList.toggle('hov', tr.dataset.c === c));
}

function renderDrill() {
  const sec = $('#drill');
  if (!selected) { sec.hidden = true; drillFips = null; return; }
  sec.hidden = false;
  const st = D.states[selected], P = D.pumas[selected];
  if (drillFips !== selected) {
    drillFips = selected;
    pSel = null; pHover = null;
    gP.replaceChildren();
    pNodes = {};
    for (const p of P.list) {
      const el = document.createElementNS(NS, 'path');
      el.setAttribute('d', p.d);
      el.setAttribute('class', 'pu');
      el.dataset.c = p.c;
      gP.appendChild(el);
      pNodes[p.c] = {el, p};
    }
    pz.resize(P.w, P.h);
    psort = {k: measure, dir: -1};
    pSvg.setAttribute('aria-label', `Map of ${st.name}'s ${P.list.length} PUMAs, shaded by the selected measure. The table below lists every value.`);
  }
  const ns = P.list.map(p => p.n).sort((a, b) => a - b);
  const median = ns.length % 2 ? ns[(ns.length - 1) / 2] : (ns[ns.length / 2 - 1] + ns[ns.length / 2]) / 2;
  const under50 = ns.filter(n => n < 50).length, under100 = ns.filter(n => n < 100).length;
  $('#dh').textContent = `Inside ${st.name}`;
  $('#dsub').textContent =
    `${P.list.length} PUMAs, with a median of ${int(median)} sampled senior renter households each` +
    (under100 ? ` — ${under100} have fewer than 100` + (under50 ? `, ${under50} fewer than 50` : '') : '') +
    `. Every figure below carries its 90% margin of error.`;
  paintPumas();
  renderPTable();
  readout();
}
function paintPumas() {
  if (!selected) return;
  const P = D.pumas[selected], st = D.states[selected], stops = ramp();
  const vals = P.list.map(p => p[measure]).filter(v => v !== null);
  const a = Math.min(...vals), b = Math.max(...vals), span = (b - a) || 1;
  for (const c in pNodes) {
    const v = pNodes[c].p[measure];
    pNodes[c].el.style.fill = v === null ? 'var(--rule)' : mix((v - a) / span, stops);
  }
  hatch($('#phatch'), P.list.filter(p => flagOf(p, measure) === 2), 0);
  const nImp = P.list.filter(p => flagOf(p, measure) === 2).length;
  const nCau = P.list.filter(p => flagOf(p, measure) === 1).length;
  $('#dflags').innerHTML = `For ${M[measure].long.toLowerCase()}: ${chip(2)} ${nImp} of ${P.list.length} PUMAs · ` +
    `${chip(1)} ${nCau} · ${chip(0)} ${P.list.length - nImp - nCau}`;
  $('#plbar').style.background = gradient(stops);
  $('#pllo').textContent = pct(a);
  $('#plhi').textContent = pct(b);
  const at = (Math.max(0, Math.min(1, (st[measure] - a) / span)) * 100).toFixed(2) + '%';
  $('#plst').style.left = at;
  $('#plstlab').style.left = at;
  $('#plstlab').textContent = `${st.abbr} ${pct(st[measure])}`;
  $('#plcap').textContent = `${M[measure].long}. Shading spans ${st.name}'s PUMAs from lowest to highest, ` +
    `so these colors are not comparable with the state map or with other states. ` +
    `Hatching marks an imprecise estimate (90% margin of error over 10 points, or CV over 30%).`;
  prings();
}
const pumaTip = p =>
  `<div class="nm">${esc(p.nm)}</div><div class="big">${pm(p, measure)}</div>` +
  `<div>${M[measure].verb} · ± is the 90% margin of error</div>` +
  `<div style="margin-top:.3rem">${int(p.n)} sampled households · ${chip(flagOf(p, measure))}</div>`;
function readout() {
  const el = $('#readout');
  const c = pSel || pHover;
  if (!c || !pNodes[c]) {
    el.innerHTML = 'Hover over or select a PUMA to see its figures. Zoom in for dense cities.';
    return;
  }
  const p = pNodes[c].p;
  const m = p[M[measure].moe], lo = Math.max(0, p[measure] - m), hi = Math.min(100, p[measure] + m);
  el.innerHTML = `<b>${esc(p.nm)}</b> · PUMA ${p.c} · ${int(p.n)} sampled · ` +
    `${M[measure].long} 90% interval ${lo.toFixed(1)}–${hi.toFixed(1)}% · ${chip(flagOf(p, measure))}<br>` +
    `<span class="v">${pm(p, 'burden')}</span> cost burdened · <span class="v">${pm(p, 'severe')}</span> severe · ` +
    `<span class="v">${pm(p, 'zero')}</span> zero income`;
}
gP.addEventListener('pointermove', e => {
  if (pz.panning() || e.pointerType === 'touch') return;
  const el = e.target.closest('.pu');
  if (!el) return;
  if (pHover !== el.dataset.c) { setPHover(el.dataset.c); readout(); }
  showTip(ptip, pwrap, pumaTip(pNodes[el.dataset.c].p), e.clientX, e.clientY);
});
gP.addEventListener('pointerleave', () => { setPHover(null); ptip.hidden = true; readout(); });
gP.addEventListener('click', e => {
  if (pz.takeClick()) return;
  const el = e.target.closest('.pu');
  if (el) selectPuma(el.dataset.c, {scrollRow: true});
});
gP.addEventListener('dblclick', e => {
  const el = e.target.closest('.pu');
  if (el) selectPuma(el.dataset.c, {zoom: true});
});
function selectPuma(c, {zoom = false, scrollRow = false} = {}) {
  pSel = c;
  prings();
  readout();
  document.querySelectorAll('#ptbody tr').forEach(tr => tr.classList.toggle('sel', tr.dataset.c === c));
  if (zoom) { pz.fit(pNodes[c].el.getBBox()); pwrap.scrollIntoView({block: 'nearest', behavior: reduce.matches ? 'auto' : 'smooth'}); }
  if (scrollRow) {
    // Scroll inside the table's own box only, never the page.
    const box = $('#ptw'), tr = $(`#ptbody tr[data-c="${c}"]`);
    if (tr) box.scrollTop = tr.offsetTop - box.clientHeight / 2 + tr.offsetHeight / 2;
  }
}
function renderPTable() {
  if (!selected) return;
  const P = D.pumas[selected], byCode = {};
  for (const p of P.list) byCode[p.c] = p;
  $('#pthead').innerHTML = headRow(PCOLS, psort);
  $('#ptbody').innerHTML = sortedBy(Object.keys(byCode), c => byCode[c], psort).map(c => {
    const p = byCode[c];
    const cls = [c === pSel ? 'sel' : '', c === pHover ? 'hov' : ''].join(' ').trim();
    return `<tr data-c="${c}" tabindex="0"${cls ? ` class="${cls}"` : ''}>` +
      `<td class="name">${esc(p.nm)}<span class="ab">PUMA ${c}</span></td>` +
      cell('burden', p) + cell('severe', p) + cell('zero', p) + relCell(p) +
      `<td>${int(p.n)}</td></tr>`;
  }).join('');
}
$('#pthead').addEventListener('click', e => sortClick(e, 'p'));
$('#ptbody').addEventListener('click', e => { const tr = e.target.closest('tr'); if (tr) selectPuma(tr.dataset.c, {zoom: true}); });
$('#ptbody').addEventListener('keydown', e => {
  const tr = e.target.closest('tr');
  if (tr && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); selectPuma(tr.dataset.c, {zoom: true}); }
});
$('#ptbody').addEventListener('pointerover', e => {
  const tr = e.target.closest('tr');
  if (tr && tr.dataset.c !== pHover) { setPHover(tr.dataset.c); readout(); }
});
$('#ptbody').addEventListener('pointerleave', () => { setPHover(null); readout(); });
$('#dclose').addEventListener('click', () => { select(null); sz.reset(); $('#stage').scrollIntoView({block: 'start'}); });
function scrollToDrill() {
  $('#drill').scrollIntoView({behavior: reduce.matches ? 'auto' : 'smooth', block: 'start'});
}

/* =================== SELECTION, MEASURE, FINDER =================== */
function select(f, {zoom = false, scroll = false, toDrill = false} = {}) {
  selected = f;
  hovered = null;
  rings();
  renderPanel();
  markRows();
  $('#find').value = f || '';
  renderDrill();
  if (zoom && f) sz.fit(nodes[f].el.getBBox());
  if (toDrill && f) scrollToDrill();
  else if (scroll) $('#stage').scrollIntoView({behavior: reduce.matches ? 'auto' : 'smooth', block: 'start'});
}
const segs = [...document.querySelectorAll('.seg button')];
function setMeasure(m) {
  measure = m;
  segs.forEach(b => {
    const on = b.dataset.m === m;
    b.setAttribute('aria-checked', String(on));
    b.tabIndex = on ? 0 : -1;
  });
  sort = {k: m, dir: -1};
  psort = {k: m, dir: -1};
  tip.hidden = true;
  ptip.hidden = true;
  paintStates(); renderPanel(); renderTable();
  paintPumas(); renderPTable(); readout();
}
segs.forEach((b, i) => {
  b.addEventListener('click', () => setMeasure(b.dataset.m));
  b.addEventListener('keydown', e => {
    const step = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    const n = segs[(i + step + segs.length) % segs.length];
    n.focus();
    setMeasure(n.dataset.m);
  });
});
const find = $('#find');
for (const f of byName) find.add(new Option(D.states[f].name, f));
find.addEventListener('change', () => {
  // Choosing a state here is a filter: open its PUMA breakdown directly.
  if (find.value) select(find.value, {zoom: true, toDrill: true});
  else { select(null); sz.reset(); }
});

/* ---------- theme changes repaint the ramp ---------- */
const repaint = () => { paintStates(); paintPumas(); };
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', repaint);
new MutationObserver(repaint).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});

setMeasure('burden');
sz.set({x: 0, y: 0, w: D.viewW});
})();
"""


HEAD = """<title>Senior Renter Cost Burden by State</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Spectral:ital,wght@0,400;0,600;1,400&family=IBM+Plex+Mono:wght@400;500;600&display=swap">
<style>__CSS__</style>"""

BODY = """<div class="page">
<header class="col">
  <p class="eyebrow">MATH 598 &middot; National extension &middot; ACS PUMS 2020&ndash;2024</p>
  <h1>Senior Renter Cost Burden by State</h1>
  <p class="standfirst">Among renter households headed by someone 65 or older, the share paying at
  least 30% of income in rent runs from __LO__ in __LOST__ to __HI__ in __HIST__. Hover over any
  state for its exact figure, or select one to break it down by PUMA.</p>
</header>

<div class="stats">
  <div class="stat accent"><span class="v">__USB__</span>
    <span class="k">of senior renter households with positive income are cost burdened (30%+)</span></div>
  <div class="stat"><span class="v">__USS__</span>
    <span class="k">are severely burdened, paying half or more of income in rent (same base)</span></div>
  <div class="stat"><span class="v">__USW__</span>
    <span class="k">senior renter households represented, from __USN__ sampled</span></div>
</div>

<div class="tb">
  <div class="seg" role="radiogroup" aria-label="Measure shown on the maps">
    <button type="button" role="radio" data-m="burden" aria-checked="true">Cost burden 30%+</button>
    <button type="button" role="radio" data-m="severe" aria-checked="false">Severe burden 50%+</button>
    <button type="button" role="radio" data-m="zero" aria-checked="false">Zero-income share</button>
  </div>
  <label class="find">Find a state <select id="find"><option value="">United States</option></select></label>
  <span style="color:var(--muted)">Select a state for its PUMA breakdown &middot; zoom with + / &minus; or pinch &middot; drag to pan</span>
</div>

<div class="stage" id="stage">
  <div class="card">
    <div class="mapwrap" id="swrap">
      <svg id="map" class="map" viewBox="0 0 __W__ __H__" role="group"
           aria-label="Map of the 50 states and DC, shaded by the selected measure">
        <defs>
          <pattern id="hatch-s" class="hatchpat" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="5"></line>
          </pattern>
        </defs>
        <g id="states"></g><g id="shatch" class="hatch"></g><g id="rings"></g>
      </svg>
      <div class="zoom">
        <button type="button" id="zin" aria-label="Zoom in">+</button>
        <button type="button" id="zout" aria-label="Zoom out">&minus;</button>
        <button type="button" id="zreset" aria-label="Reset view">&#8634;</button>
      </div>
      <div class="tip" id="tip" hidden></div>
    </div>
    <div class="legend">
      <span id="lglo"></span>
      <div class="bar" id="lgbar"><span class="us" id="lgus"></span><span class="uslab" id="lguslab"></span></div>
      <span id="lghi"></span>
      <span class="cap" id="lgcap"></span>
    </div>
  </div>
  <aside class="card panel" id="panel" aria-live="polite"></aside>
</div>

<section id="drill" hidden aria-labelledby="dh">
  <div class="drillhead">
    <div>
      <p class="eyebrow">PUMA breakdown</p>
      <h3 id="dh"></h3>
      <p class="sub" id="dsub"></p>
      <p id="dflags"></p>
    </div>
    <button type="button" id="dclose">&uarr; Back to all states</button>
  </div>
  <div class="card">
    <div class="readout" id="readout" aria-live="polite"></div>
    <div class="mapwrap" id="pwrap">
      <svg id="pmap" class="map pmap" viewBox="0 0 1000 1000" preserveAspectRatio="xMidYMid meet" role="img">
        <defs>
          <pattern id="hatch-p" class="hatchpat" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="5"></line>
          </pattern>
        </defs>
        <g id="pumas"></g><g id="phatch" class="hatch"></g><g id="prings"></g>
      </svg>
      <div class="zoom">
        <button type="button" id="pzin" aria-label="Zoom in">+</button>
        <button type="button" id="pzout" aria-label="Zoom out">&minus;</button>
        <button type="button" id="pzreset" aria-label="Reset view">&#8634;</button>
      </div>
      <div class="tip" id="ptip" hidden></div>
    </div>
    <div class="legend">
      <span id="pllo"></span>
      <div class="bar" id="plbar"><span class="us" id="plst"></span><span class="uslab" id="plstlab"></span></div>
      <span id="plhi"></span>
      <span class="cap" id="plcap"></span>
    </div>
  </div>
  <div class="ptw" id="ptw"><table>
    <thead id="pthead"></thead><tbody id="ptbody"></tbody>
  </table></div>
  <p style="font-size:.85rem;color:var(--muted);margin-top:.6rem">&plusmn; is the 90% margin of error.
  Reliability applies to the measure on the map. Select a row to find the PUMA on the map.</p>
</section>

<section>
  <div class="col">
    <h3>Every state</h3>
    <p>Sorted by the measure on the map. Select a column heading to re-sort, or a row to find
    that state on the map and open its PUMAs. Every rate is shown with its 90% margin of error;
    the reliability column applies to the measure on the map.</p>
  </div>
  <div class="tw"><table>
    <thead id="thead"></thead><tbody id="tbody"></tbody><tfoot id="tfoot"></tfoot>
  </table></div>
</section>

<section>
  <div class="col"><h3>How to read this</h3></div>
  <div class="notes">
    <div><h4>Margins of error</h4>
      <p>Every &plusmn; is a 90% margin of error from the 80 replicate weights, using the Census
      successive-difference method. An estimate is <b>imprecise</b> (hatched) if its margin exceeds
      10 points or its coefficient of variation exceeds 30%, and <b>use with caution</b> above 5 points
      or 15%. Burden rates are reliable in __SREL__ of 51 states but in only __PREL__ of __NPUMA__
      PUMAs; __PIMP__ PUMAs are imprecise. These margins leave out error from imputed values, so
      they are a lower bound.</p></div>
    <div><h4>Who is counted</h4>
      <p>Renter households (<code>TEN = 3</code>) in housing units rather than group quarters,
      headed by someone 65 or older, weighted with <code>WGTP</code>. Cost burden is gross rent at
      30% or more of household income; severe burden is 50% or more. Records the Census top-codes
      at &ldquo;101% or more&rdquo; count in both.</p></div>
    <div><h4>Households with no income</h4>
      <p>The Census puts households reporting no income or a net loss in &ldquo;not computed,&rdquo;
      so the burden rates cover only households with a computable ratio. The __ZN__ sampled
      zero-income households (__ZWP__ of all senior renter households) are reported separately.
      Counting them as burdened instead moves the US cost-burden rate from __USB0__ to __USBA__
      (__USBD__ points).</p></div>
    <div><h4>Source and checks</h4>
      <p>ACS PUMS 2020&ndash;2024 5-year national housing file: __REC__ records streamed and
      filtered to __USN__ senior renter households, Puerto Rico excluded. Alabama reproduces the
      separately verified Alabama pipeline exactly, estimates and standard errors both. The
      __NPUMA__-PUMA table adds back up to every state, and every PUMA is matched to a 2020 Census
      boundary. __UNX__ households have a missing ratio not explained by zero income.</p></div>
  </div>
</section>

<footer>MATH 598 research project &middot; national extension of the Alabama pipeline &middot;
every figure on this page is read from outputs/national at build time.</footer>
</div>
<script type="application/json" id="d">__DATA__</script>
<script>__JS__</script>"""


FLAG_CODE = {"reliable": 0, "use with caution": 1, "imprecise": 2}


def _unc(r) -> dict:
    """Uncertainty fields for one state, PUMA or the US row, keyed for the page."""
    return {
        "bm": _num(r.burden_moe, 4), "sm": _num(r.severe_moe, 4),
        "zm": _num(r.zero_income_moe, 4),
        "bf": FLAG_CODE[r.burden_flag], "sf": FLAG_CODE[r.severe_flag],
        "zf": FLAG_CODE[r.zero_income_flag],
        "ba": _num(r.burden_alt_pct, 4), "bd": _num(r.burden_alt_diff_pts, 4),
        "bdm": _num(r.burden_alt_diff_moe, 4),
        "sa": _num(r.severe_alt_pct, 4), "sd": _num(r.severe_alt_diff_pts, 4),
        "sdm": _num(r.severe_alt_diff_moe, 4),
        "zp": int(r.zero_paying_rent_n),
    }


def _num(v, nd=6):
    """JSON-safe number: NaN becomes null rather than an invalid token."""
    v = float(v)
    return None if math.isnan(v) else round(v, nd)


def build() -> None:
    """Assemble the page from the state and PUMA tables written by run_national."""
    states = pd.read_csv(national.STATE_CSV, dtype={"state_fips": str})
    pumas = pd.read_csv(national.PUMA_CSV, dtype={"state_fips": str, "PUMA": str})
    shapes, view_h = state_shapes()

    if {s["fips"] for s in shapes} != set(states.state_fips):
        raise ValueError("State map shapes and state table cover different states")

    # Every PUMA with data must have a boundary, and vice versa.
    geo = puma_shapes(sorted(states.state_fips))
    stats = pumas.set_index(["state_fips", "PUMA"])
    shape_keys = {(f, p["c"]) for f, v in geo.items() for p in v["list"]}
    data_keys = set(stats.index)
    if shape_keys != data_keys:
        raise ValueError(
            f"PUMA boundaries and PUMA table disagree: {len(data_keys - shape_keys)} PUMAs "
            f"without a boundary, {len(shape_keys - data_keys)} boundaries without data")
    for fips, v in geo.items():
        for p in v["list"]:
            r = stats.loc[(fips, p["c"])]
            p.update({"n": int(r.n_unweighted), "burden": _num(r.burden_rate_pct),
                      "severe": _num(r.severe_burden_rate_pct), "zero": _num(r.zero_income_pct),
                      **_unc(r)})
    log.info("Matched %d PUMA boundaries to PUMA figures, 1:1", len(shape_keys))

    # US figures come from the run's own US row, which carries replicate SEs.
    # Check them against a rebuild from the state table.
    u = pd.read_csv(national.EXTRA_OUTPUTS["us"]).iloc[0]
    wm = states["wgt_measurable"]
    rebuilt = float((states.burden_rate_pct * wm).sum() / wm.sum())
    if abs(rebuilt - u.burden_rate_pct) > 1e-9:
        raise ValueError(f"US burden rate {u.burden_rate_pct} != state rebuild {rebuilt}")
    us = {
        "burden": float(u.burden_rate_pct), "severe": float(u.severe_burden_rate_pct),
        "zero": float(u.zero_income_pct), "n": int(u.n_unweighted),
        "w": float(u.wgt_households), **_unc(u),
    }
    data = {
        "viewW": VIEW_W, "viewH": view_h, "small": 1000, "shapes": shapes, "us": us,
        "pumas": geo,
        "states": {r.state_fips: {
            "abbr": r.state_abbr, "name": r.state_name,
            "n": int(r.n_unweighted), "nm": int(r.n_measurable), "w": float(r.wgt_households),
            "burden": _num(r.burden_rate_pct), "severe": _num(r.severe_burden_rate_pct),
            "zero": _num(r.zero_income_pct),
            "zero_n": int(r.zero_income_n), "top_n": int(r.topcoded_n), **_unc(r),
        } for r in states.itertuples()},
    }

    lo = states.loc[states.burden_rate_pct.idxmin()]
    hi = states.loc[states.burden_rate_pct.idxmax()]
    mn = states.loc[states.n_unweighted.idxmin()]
    mx = states.loc[states.n_unweighted.idxmax()]
    pn = pumas.n_unweighted
    fill = {
        "__LO__": f"{lo.burden_rate_pct:.1f}%", "__LOST__": lo.state_name,
        "__HI__": f"{hi.burden_rate_pct:.1f}%", "__HIST__": hi.state_name,
        "__USB__": f"{us['burden']:.1f}% <span class=\"pmv\">±{us['bm']:.1f}</span>",
        "__USS__": f"{us['severe']:.1f}% <span class=\"pmv\">±{us['sm']:.1f}</span>",
        "__USW__": f"{us['w'] / 1e6:.2f} million", "__USN__": f"{us['n']:,}",
        "__MINN__": f"{mn.n_unweighted:,}", "__MINST__": mn.state_name,
        "__MAXN__": f"{mx.n_unweighted:,}", "__MAXST__": mx.state_name,
        "__PMED__": f"{int(pn.median()):,}", "__P100__": f"{int((pn < 100).sum()):,}",
        "__P50__": f"{int((pn < 50).sum()):,}", "__NPUMA__": f"{len(pumas):,}",
        "__ZN__": f"{int(states.zero_income_n.sum()):,}",
        "__ZWP__": f"{us['zero']:.1f}%",
        "__USB0__": f"{us['burden']:.1f}%", "__USBA__": f"{us['ba']:.1f}%",
        "__USBD__": f"{'+' if us['bd'] >= 0 else '−'}{abs(us['bd']):.1f} ± {us['bdm']:.1f}",
        "__SREL__": str(int((states.burden_flag == "reliable").sum())),
        "__PREL__": f"{int((pumas.burden_flag == 'reliable').sum()):,}",
        "__PIMP__": f"{int((pumas.burden_flag == 'imprecise').sum()):,}",
        "__ZW__": f"{states.zero_income_wgt.sum():,.0f}",
        "__REC__": f"{int(states.all_records.sum()):,}",
        "__UNX__": f"{int(states.unexplained_null_n.sum()):,}",
        "__W__": str(VIEW_W), "__H__": str(view_h),
    }
    body = BODY
    for token, value in fill.items():
        body = body.replace(token, value)
    body = (body.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
                .replace("__JS__", JS))
    head = HEAD.replace("__CSS__", CSS)

    leftover = [t for t in fill if t in body] + (["__CSS__"] if "__CSS__" in head else [])
    if leftover:
        raise ValueError(f"Unfilled template tokens: {leftover}")

    national.OUT_DIR.mkdir(parents=True, exist_ok=True)
    # The Artifact host supplies its own document skeleton, so the published
    # copy is a bare fragment; the repo copy needs the doctype to avoid quirks mode.
    MAP_FRAGMENT.write_text(head + "\n" + body)
    MAP_HTML.write_text(
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        + head + "\n</head>\n<body>\n" + body + "\n</body>\n</html>\n")
    log.info("Wrote %s (%.2f MB)", MAP_HTML, MAP_HTML.stat().st_size / 1e6)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build()
