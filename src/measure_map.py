"""Build the interactive two-measure map that the paper links to.

A reader of the paper sees three static national panels. This page lets them
do what the figure cannot: pick a measure, click a state, and read any one
PUMA's two estimates with their margins of error.

Geometry comes from `national_map` unchanged --- `state_shapes()` and
`puma_shapes()` --- so this page, the state map and the factor page all draw
the same country and the same PUMA boundaries, and none of them has its own
projection to drift.

The page loads no library and makes no network request: paths and data are
substituted into the template here.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import national, national_map

log = logging.getLogger(__name__)

OUT_HTML = national.OUT_DIR / "measure_map.html"

# Palette: blue for the ratio measure, orange for the residual measure, the
# two poles of the difference view. Steps are the sequential ramps used in the
# paper's figures, so a shade means the same thing in print and on screen.
BLUE = ["#eaf2fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#0d366b"]
ORANGE = ["#fdf0ea", "#fbdccd", "#f6bd9f", "#ef9a71", "#e5753f", "#bf5a2a", "#6b2e12"]
DIVERGE = ["#0d366b", "#3987e5", "#9ec5f4", "#f0efec", "#f0a3a2", "#e34948", "#8f2322"]


def _rates() -> pd.DataFrame:
    """Both model-based measures per PUMA, with their margins."""
    est = pd.read_csv(national.OUT_DIR / "puma_model_estimates.csv",
                      dtype={"state_fips": str, "PUMA": str})
    res = pd.read_csv(national.OUT_DIR / "puma_residual_model_estimates.csv",
                      dtype={"state_fips": str, "PUMA": str})
    df = est[["state_fips", "PUMA", "state_abbr", "state_name", "n_unweighted",
              "senior_renter_households", "model_burden_pct",
              "model_burden_moe", "direct_burden_pct", "direct_burden_moe",
              "model_severe_pct"]].merge(
        res[["state_fips", "PUMA", "model_residual_poor_pct",
             "model_residual_poor_moe", "direct_residual_poor_pct"]],
        on=["state_fips", "PUMA"], how="left", validate="1:1")
    if df.model_residual_poor_pct.isna().any():
        raise ValueError("Some PUMAs have no residual income estimate")
    df["gap"] = df.model_residual_poor_pct - df.model_burden_pct
    return df


def _state_rollup(df: pd.DataFrame) -> pd.DataFrame:
    """Household-weighted state means of each measure, for the overview."""
    g = df.groupby(["state_fips", "state_abbr", "state_name"], as_index=False)
    out = g.apply(lambda x: pd.Series({
        "burden": np.average(x.model_burden_pct, weights=x.senior_renter_households),
        "resid": np.average(x.model_residual_poor_pct,
                            weights=x.senior_renter_households),
        "households": float(x.senior_renter_households.sum()),
        "n_pumas": int(len(x)),
    }), include_groups=False)
    out["gap"] = out.resid - out.burden
    return out


def build() -> dict:
    df = _rates()
    states = _state_rollup(df)
    shapes, view_h = national_map.state_shapes()
    fips = sorted(df.state_fips.unique())
    pumas = national_map.puma_shapes(fips)

    # Every PUMA drawn must have a figure, and every figure a shape.
    for f in fips:
        drawn = {i["c"] for i in pumas[f]["list"]}
        have = set(df.loc[df.state_fips == f, "PUMA"])
        if drawn != have:
            raise ValueError(f"State {f}: {len(drawn ^ have)} PUMAs differ "
                             "between boundaries and estimates")

    srow = states.set_index("state_fips")
    state_data = {
        r["fips"]: {
            "ab": srow.at[r["fips"], "state_abbr"],
            "nm": srow.at[r["fips"], "state_name"],
            "b": round(float(srow.at[r["fips"], "burden"]), 1),
            "r": round(float(srow.at[r["fips"], "resid"]), 1),
            "g": round(float(srow.at[r["fips"], "gap"]), 1),
            "hh": int(srow.at[r["fips"], "households"]),
            "np": int(srow.at[r["fips"], "n_pumas"]),
        } for r in shapes if r["fips"] in srow.index
    }

    puma_data = {}
    for f in fips:
        sub = df[df.state_fips == f].set_index("PUMA")
        puma_data[f] = {
            c: [round(float(sub.at[c, "model_burden_pct"]), 1),
                round(float(sub.at[c, "model_burden_moe"]), 1),
                round(float(sub.at[c, "model_residual_poor_pct"]), 1),
                round(float(sub.at[c, "model_residual_poor_moe"]), 1),
                int(sub.at[c, "n_unweighted"]),
                int(sub.at[c, "senior_renter_households"]),
                round(float(sub.at[c, "model_severe_pct"]), 1)]
            for c in sub.index
        }

    payload = {
        "states": state_data,
        "shapes": [{"f": r["fips"], "d": r["d"], "cx": r["cx"], "cy": r["cy"],
                    "t": r["tiny"]} for r in shapes],
        "viewH": view_h, "viewW": national_map.VIEW_W,
        "pumaGeom": {f: pumas[f] for f in fips},
        "pumaData": puma_data,
        "palette": {"b": BLUE, "r": ORANGE, "g": DIVERGE},
        "national": {
            "b": round(float(np.average(df.model_burden_pct,
                                        weights=df.senior_renter_households)), 1),
            "r": round(float(np.average(df.model_residual_poor_pct,
                                        weights=df.senior_renter_households)), 1),
            "n": int(len(df)),
        },
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    if "__DATA__" in html or "__" in html.split("<script>")[0][:200]:
        raise ValueError("Template token left unfilled")
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    mb = OUT_HTML.stat().st_size / 1e6
    log.info("Wrote %s (%.1f MB, %d states, %d PUMAs)",
             OUT_HTML.name, mb, len(state_data), len(df))
    if mb > 15:
        raise ValueError(f"Page is {mb:.1f} MB; the artifact limit is 16 MB")
    return {"path": OUT_HTML, "mb": mb, "n_pumas": len(df)}


TEMPLATE = r"""<title>Two Measures of Senior Rent Burden</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>
/* Layout: a measure switch above one map that swaps between country and state. */
:root{
  --ink:#16161a; --ink2:#5b5b63; --ink3:#8b8b93;
  --bg:#fbfbfa; --card:#ffffff; --line:#e3e3df;
  --blue:#2a78d6; --orange:#e5753f; --focus:#2a78d6;
  --sans:'Inter',system-ui,-apple-system,sans-serif;
  --disp:'Space Grotesk','Inter',system-ui,sans-serif;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --ink:#f1f0ec; --ink2:#b9b8b1; --ink3:#868580;
  --bg:#131315; --card:#1c1c1f; --line:#34343a;
  --blue:#5598e7; --orange:#ef9a71; --focus:#5598e7; color-scheme:dark;}}
:root[data-theme="dark"]{
  --ink:#f1f0ec; --ink2:#b9b8b1; --ink3:#868580;
  --bg:#131315; --card:#1c1c1f; --line:#34343a;
  --blue:#5598e7; --orange:#ef9a71; --focus:#5598e7; color-scheme:dark;}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font-family:var(--sans);margin:0;
     padding-left:max(16px,env(safe-area-inset-left,0px));
     padding-right:max(16px,env(safe-area-inset-right,0px));
     padding-block:22px 40px;line-height:1.5}
.wrap{max-width:980px;margin:0 auto}
h1{font-family:var(--disp);font-size:clamp(20px,3.4vw,27px);margin:0 0 4px;
   letter-spacing:-.015em;text-wrap:balance}
.sub{color:var(--ink2);font-size:14px;margin:0 0 18px;max-width:66ch}
.switch{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:14px}
.switch button{font:inherit;font-size:13px;font-weight:500;cursor:pointer;
  background:var(--card);color:var(--ink2);border:1px solid var(--line);
  border-radius:7px;padding:7px 12px}
.switch button[aria-pressed="true"]{background:var(--ink);color:var(--bg);
  border-color:var(--ink)}
.switch button:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
  padding:14px}
.bar{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:8px}
.bar h2{font-family:var(--disp);font-size:15px;margin:0;font-weight:600}
.bar .hint{color:var(--ink3);font-size:12px}
.back{font:inherit;font-size:12.5px;cursor:pointer;background:none;
  border:1px solid var(--line);border-radius:6px;padding:4px 10px;color:var(--ink2)}
svg{display:block;width:100%;height:auto;max-width:100%;touch-action:manipulation}
path.area{stroke:var(--card);stroke-width:.5;cursor:pointer;
  transition:opacity .12s}
path.area:hover,path.area:focus{opacity:.72;outline:none}
path.area.sel{stroke:var(--ink);stroke-width:1.4}
.key{display:flex;align-items:center;gap:2px;margin-top:12px;flex-wrap:wrap}
.key i{width:30px;height:11px;display:block;border-radius:2px}
.key span{font-size:11px;color:var(--ink3);
          font-variant-numeric:tabular-nums;margin:0 7px 0 3px}
.tip{position:fixed;pointer-events:none;z-index:20;background:var(--card);
  border:1px solid var(--line);border-radius:9px;padding:9px 11px;font-size:12.5px;
  box-shadow:0 6px 22px rgba(0,0,0,.14);max-width:252px;line-height:1.45}
.tip b{font-family:var(--disp);display:block;margin-bottom:5px;font-size:13px}
.tip table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
.tip td{padding:1px 0}
.tip td:last-child{text-align:right;padding-left:12px;font-weight:500}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:5px}
.note{color:var(--ink3);font-size:12px;margin-top:14px;max-width:72ch}
table.rank{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:12px;
  font-variant-numeric:tabular-nums}
table.rank th{text-align:left;font-weight:600;color:var(--ink2);font-size:11px;
  text-transform:uppercase;letter-spacing:.04em;border-bottom:1px solid var(--line);
  padding:5px 7px 5px 0}
table.rank td{padding:4px 7px 4px 0;border-bottom:1px solid var(--line)}
table.rank td:not(:first-child){text-align:right}
.scroll{overflow-x:auto}
</style>

<div class="wrap">
  <h1>Two measures of senior rent burden</h1>
  <p class="sub">Model-based estimates for every Public Use Microdata Area, from
  the 2020&ndash;2024 American Community Survey. Cost burden counts households
  paying 30% or more of income in rent. Residual income poverty counts those
  left with less than the poverty threshold for their household size after
  rent. Click a state to open its PUMAs.</p>

  <div class="switch" role="group" aria-label="Measure">
    <button id="mb" aria-pressed="true">Cost burden</button>
    <button id="mr" aria-pressed="false">Residual income poverty</button>
    <button id="mg" aria-pressed="false">Difference</button>
  </div>

  <div class="card">
    <div class="bar">
      <h2 id="ttl">United States</h2>
      <span class="hint" id="hint">Click a state to zoom in</span>
      <button class="back" id="back" hidden>&larr; Back to all states</button>
    </div>
    <div id="map"></div>
    <div class="key" id="key"></div>
    <div class="scroll"><table class="rank" id="rank" hidden></table></div>
  </div>
  <p class="note" id="note"></p>
</div>
<div class="tip" id="tip" hidden></div>

<script>
const D = __DATA__;
const $ = s => document.querySelector(s);
let measure = 'b', state = null;

const LABEL = {b:'Cost burden', r:'Residual income poverty', g:'Difference'};
const UNIT  = {b:'%', r:'%', g:' pts'};

/* Bins are fixed across views so a colour means the same share whether the
   page is showing the country or one state. */
function bins(m){
  if(m === 'g') return [-20,-12,-6,0,6,12];
  return [40,46,52,58,64,70];
}
function colour(m, v){
  if(v === null || v === undefined || Number.isNaN(v)) return 'var(--line)';
  const b = bins(m), p = D.palette[m];
  let i = 0; while(i < b.length && v >= b[i]) i++;
  return p[i];
}
function fmt(v, m){ return (v>0&&m==='g'?'+':'') + v.toFixed(1) + UNIT[m]; }

function drawKey(){
  const b = bins(measure), p = D.palette[measure];
  $('#key').innerHTML = p.map((c,i) =>
    `<i style="background:${c}"></i>` +
    (i < b.length ? `<span>${b[i]}${measure==='g'?'':''}</span>` : '')
  ).join('') + `<span style="margin-left:6px">${measure==='g'
    ? 'points, residual income poverty minus cost burden' : '% of senior renter households'}</span>`;
}

function tipHTML(name, sub, b, bm, r, rm, extra){
  const row = (dot,lab,val) =>
    `<tr><td><span class="dot" style="background:${dot}"></span>${lab}</td><td>${val}</td></tr>`;
  return `<b>${name}</b>${sub?`<div style="color:var(--ink3);font-size:11.5px;margin:-3px 0 6px">${sub}</div>`:''}
    <table>
      ${row('var(--blue)','Cost burden', b.toFixed(1)+'%' + (bm!==null?` &plusmn; ${bm.toFixed(1)}`:''))}
      ${row('var(--orange)','Residual income poverty', r.toFixed(1)+'%' + (rm!==null?` &plusmn; ${rm.toFixed(1)}`:''))}
      ${row('transparent','Difference', fmt(r-b,'g'))}
    </table>${extra||''}`;
}

const tip = $('#tip');
function showTip(e, html){
  tip.innerHTML = html; tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = e.clientX + 14, y = e.clientY + 14;
  if(x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
  if(y + r.height > innerHeight - 8) y = e.clientY - r.height - 14;
  tip.style.left = Math.max(8,x) + 'px'; tip.style.top = Math.max(8,y) + 'px';
}
function hideTip(){ tip.hidden = true; }

function drawNation(){
  state = null;
  $('#ttl').textContent = 'United States';
  $('#hint').textContent = 'Click a state to zoom in';
  $('#back').hidden = true;
  $('#rank').hidden = true;
  const paths = D.shapes.map(s => {
    const d = D.states[s.f];
    if(!d) return '';
    const v = measure==='b'?d.b:measure==='r'?d.r:d.g;
    return `<path class="area" d="${s.d}" fill="${colour(measure,v)}"
      data-f="${s.f}" tabindex="0" role="button"
      aria-label="${d.nm}, ${LABEL[measure]} ${fmt(v,measure)}"></path>`;
  }).join('');
  $('#map').innerHTML =
    `<svg viewBox="0 0 ${D.viewW} ${D.viewH}" role="img"
      aria-label="United States by ${LABEL[measure]}">${paths}</svg>`;
  $('#map').querySelectorAll('path').forEach(p => {
    const d = D.states[p.dataset.f];
    p.onmousemove = e => showTip(e, tipHTML(d.nm, `${d.np} PUMAs &middot; ${d.hh.toLocaleString()} senior renter households`, d.b, null, d.r, null,
      `<div style="color:var(--ink3);font-size:11.5px;margin-top:6px">Click to open PUMAs</div>`));
    p.onmouseleave = hideTip;
    p.onclick = () => drawState(p.dataset.f);
    p.onkeydown = e => { if(e.key==='Enter'||e.key===' '){e.preventDefault();drawState(p.dataset.f);} };
  });
  $('#note').textContent =
    `Nationally ${D.national.b}% of senior renter households are cost burdened and ${D.national.r}% are residual income poor, across ${D.national.n.toLocaleString()} PUMAs. State values are household-weighted means of their PUMAs.`;
  drawKey();
}

function drawState(f){
  state = f;
  const meta = D.states[f], geom = D.pumaGeom[f], vals = D.pumaData[f];
  $('#ttl').textContent = meta.nm;
  $('#hint').textContent = `${meta.np} PUMAs`;
  $('#back').hidden = false;
  const paths = geom.list.map(p => {
    const v = vals[p.c]; if(!v) return '';
    const x = measure==='b'?v[0]:measure==='r'?v[2]:v[2]-v[0];
    return `<path class="area" d="${p.d}" fill="${colour(measure,x)}"
      data-c="${p.c}" tabindex="0" role="button"
      aria-label="${p.nm}, ${LABEL[measure]} ${fmt(x,measure)}"></path>`;
  }).join('');
  $('#map').innerHTML =
    `<svg viewBox="0 0 ${geom.w} ${geom.h}" style="max-height:clamp(340px,60vh,620px)"
      preserveAspectRatio="xMidYMid meet" role="img"
      aria-label="${meta.nm} PUMAs by ${LABEL[measure]}">${paths}</svg>`;
  const byCode = Object.fromEntries(geom.list.map(p => [p.c, p.nm]));
  $('#map').querySelectorAll('path').forEach(p => {
    const v = vals[p.dataset.c];
    p.onmousemove = e => showTip(e, tipHTML(
      byCode[p.dataset.c] || ('PUMA ' + p.dataset.c),
      `PUMA ${p.dataset.c} &middot; ${v[4]} sampled, ${v[5].toLocaleString()} households`,
      v[0], v[1], v[2], v[3],
      `<div style="color:var(--ink3);font-size:11.5px;margin-top:6px">Severely burdened ${v[6]}%. Margins are 90%.</div>`));
    p.onmouseleave = hideTip;
  });

  /* Where the two measures disagree most in this state. */
  const rows = geom.list.map(p => {
    const v = vals[p.c];
    return {nm: byCode[p.c], c: p.c, b: v[0], r: v[2], g: v[2]-v[0]};
  }).sort((a,z) => Math.abs(z.g) - Math.abs(a.g)).slice(0,5);
  $('#rank').hidden = false;
  $('#rank').innerHTML =
    `<tr><th>Where the two measures disagree most</th><th>Burden</th>
     <th>Residual</th><th>Diff.</th></tr>` +
    rows.map(r => `<tr><td>${r.nm}</td><td>${r.b.toFixed(1)}%</td>
      <td>${r.r.toFixed(1)}%</td><td>${fmt(r.g,'g')}</td></tr>`).join('');
  $('#note').textContent =
    `${meta.nm}: ${meta.b.toFixed(1)}% cost burdened, ${meta.r.toFixed(1)}% residual income poor, across ${meta.np} PUMAs. Hover a PUMA for both estimates with their 90% margins of error.`;
  drawKey();
  hideTip();
}

['b','r','g'].forEach(m => {
  $('#m'+m).onclick = () => {
    measure = m;
    ['b','r','g'].forEach(k => $('#m'+k).setAttribute('aria-pressed', String(k===m)));
    state ? drawState(state) : drawNation();
  };
});
$('#back').onclick = drawNation;
addEventListener('scroll', hideTip, {passive:true});
drawNation();
</script>
"""


if __name__ == "__main__":                                      # pragma: no cover
    from .logging_setup import setup_logging
    setup_logging()
    build()
