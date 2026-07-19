"""Minimal local web front-end for the VAWT airfoil-selection pipeline.

Old-style server-rendered HTML, no JavaScript framework. A run is executed in
a background thread; the status page auto-refreshes (classic <meta refresh>)
until the ranking and explainable report are ready.

Run:   .venv/bin/python webapp.py
Then open http://127.0.0.1:5050

Port 5050 by default (macOS AirPlay Receiver squats on 5000). Override with
the PORT environment variable.
"""

import glob
import os
import pathlib
import re
import threading
import traceback
import uuid

import pandas as pd
from flask import (Flask, Response, abort, redirect, request,
                   send_from_directory, url_for)
from werkzeug.utils import secure_filename

from vawt_airfoil.airfoils import get_airfoil
from vawt_airfoil.dmst import Rotor
from vawt_airfoil.pipeline import DEFAULT_CANDIDATES, run_pipeline

APP_DIR = pathlib.Path(__file__).parent
RUNS_DIR = APP_DIR / "runs"
UPLOAD_DIR = RUNS_DIR / "uploads"
RUNS_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
JOBS = {}  # id -> dict(state, done, total, current, error, out_dir, meta)

# Optional shared-password gate. When APP_PASSWORD is set (e.g. on a public
# host), every page requires HTTP basic auth with that password; the username
# is ignored. Left unset locally, so localhost use is unchanged.
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")


@app.before_request
def _require_password():
    if not APP_PASSWORD:
        return  # auth disabled (e.g. local development)
    auth = request.authorization
    if auth and auth.password == APP_PASSWORD:
        return
    return Response(
        "Password required.", 401,
        {"WWW-Authenticate": 'Basic realm="VAWT Airfoil Selector"'})

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>{head}
<style>
 body {{ font: 15px/1.5 Georgia, 'Times New Roman', serif; color: #111;
        background: #f4f4ee; max-width: 760px; margin: 1.5rem auto; padding: 0 1rem; }}
 h1 {{ font-size: 1.5rem; border-bottom: 2px solid #333; padding-bottom: .3rem; }}
 h2 {{ font-size: 1.15rem; margin-top: 1.6rem; }}
 fieldset {{ border: 1px solid #999; margin: 1rem 0; padding: .8rem 1rem; background: #fff; }}
 legend {{ font-weight: bold; padding: 0 .4rem; }}
 label {{ display: inline-block; }}
 input[type=text], input[type=number], textarea, select {{
        font: 14px monospace; padding: 3px 5px; border: 1px solid #888; }}
 textarea {{ width: 100%; }}
 table {{ border-collapse: collapse; background: #fff; width: 100%; }}
 td, th {{ border: 1px solid #bbb; padding: 4px 10px; text-align: left; font-size: 14px; }}
 th {{ background: #e8e8e0; }}
 tr:first-child td {{ font-weight: bold; }}
 .btn {{ font: bold 15px serif; padding: 6px 18px; background: #333; color: #fff;
        border: none; cursor: pointer; }}
 .note {{ color: #555; font-size: 13px; }}
 img {{ max-width: 100%; border: 1px solid #ccc; background: #fff; margin: .4rem 0; }}
 a {{ color: #1a5db8; }}
 .bar {{ background: #ddd; height: 18px; border: 1px solid #999; }}
 .bar > div {{ background: #333; height: 100%; }}
</style></head><body>
{body}
</body></html>"""


def render(title, body, head=""):
    return PAGE.format(title=title, body=body, head=head)


# A valid airfoil token starts with a letter and contains a digit, with an
# optional "-source" suffix (naca0018, s1046, sg6043-il). This lets us drop
# junk when someone pastes a full display name like "S1046 17% (Danny Howell)".
_AIRFOIL_TOKEN = re.compile(r"^[A-Za-z][A-Za-z0-9]*\d[A-Za-z0-9]*(-[A-Za-z0-9]+)*$")


def parse_airfoil_specs(text):
    """Turn free-form textarea input into a clean list of airfoil specs.

    Entries may be separated by commas or newlines; within an entry, extra
    words (thickness, author, description) are ignored. A .dat path is kept
    whole. Returns (specs, dropped_tokens).
    """
    specs, dropped = [], []
    for entry in re.split(r"[,\n]", text):
        entry = entry.strip()
        if not entry:
            continue
        if entry.lower().endswith(".dat"):
            specs.append(entry)
            continue
        # Merge a letters-only word with a following number word, so display
        # forms like "DU 06-W-200", "FX 63-137" or "E 479" become one token.
        raw = entry.split()
        toks, i = [], 0
        while i < len(raw):
            if (re.fullmatch(r"[A-Za-z]+", raw[i]) and i + 1 < len(raw)
                    and raw[i + 1][:1].isdigit()):
                toks.append(raw[i] + raw[i + 1])
                i += 2
            else:
                toks.append(raw[i])
                i += 1
        for tok in toks:
            if _AIRFOIL_TOKEN.match(tok):
                specs.append(tok)
            elif tok:
                dropped.append(tok)
    # de-duplicate, keep order
    seen, out = set(), []
    for s in specs:
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out, dropped


def find_wind_csvs():
    """CSV files under data/ that carry a wind_speed_m_s column."""
    found = []
    for p in sorted(glob.glob(str(APP_DIR / "data" / "*.csv"))):
        try:
            cols = pd.read_csv(p, nrows=0).columns
            if "wind_speed_m_s" in cols:
                found.append(os.path.relpath(p, APP_DIR))
        except Exception:
            pass
    return found


@app.route("/")
def index():
    csvs = find_wind_csvs()
    default_csv = next((c for c in csvs if "EGLC0" in c and "hourly" in c), csvs[0] if csvs else "")
    options = "\n".join(
        f'<option value="{c}"{" selected" if c == default_csv else ""}>{c}</option>'
        for c in csvs
    )
    airfoil_text = " ".join(DEFAULT_CANDIDATES)
    body = f"""
<h1>VAWT Airfoil Selector</h1>
<p class="note">Ranks airfoils by site-specific annual energy production for a small
vertical-axis (H-rotor) wind turbine, and explains the result. Wind &rarr; Weibull fit
&rarr; NeuralFoil polars &rarr; DMST rotor model &rarr; AEP.</p>
<form method="post" action="{url_for('run')}" enctype="multipart/form-data">
 <fieldset><legend>1. Wind data</legend>
  <label>Existing file: <select name="wind_csv">{options}</select></label><br><br>
  <label>&hellip; or upload a CSV (needs a <code>wind_speed_m_s</code> column):
   <input type="file" name="upload" accept=".csv"></label><br>
  <p class="note">Anemometer height 10 m. Hub height
   <input type="number" name="hub_height" value="10" step="1" min="1" style="width:5em"> m,
   shear exponent
   <input type="number" name="shear" value="0.14" step="0.01" min="0" style="width:5em">.</p>
 </fieldset>
 <fieldset><legend>2. Rotor</legend>
  <label>Radius <input type="number" name="radius" value="1.0" step="0.1" min="0.1" style="width:5em"> m</label> &nbsp;
  <label>Height <input type="number" name="height" value="2.0" step="0.1" min="0.1" style="width:5em"> m</label> &nbsp;
  <label>Blades <input type="number" name="blades" value="3" step="1" min="1" style="width:4em"></label> &nbsp;
  <label>Chord <input type="number" name="chord" value="0.10" step="0.01" min="0.01" style="width:5em"> m</label>
 </fieldset>
 <fieldset><legend>3. Airfoils to compare</legend>
  <p class="note">Space/newline separated. Use bundled names (<code>naca0018</code>),
   <a href="http://airfoiltools.com/userairfoil/index" target="_blank">airfoiltools.com</a>
   ids (<code>sg6043-il</code>, downloaded automatically), or paths to local .dat files.</p>
  <textarea name="airfoils" rows="4">{airfoil_text}</textarea><br>
  <label>Reference (baseline for the explanation):
   <input type="text" name="reference" value="naca0018" style="width:10em"></label>
 </fieldset>
 <p><button class="btn" type="submit">Run ranking</button>
  <span class="note">A full 24-airfoil run takes ~10 minutes.</span></p>
</form>
"""
    return render("VAWT Airfoil Selector", body)


def _worker(job_id, wind_csv, out_dir, params):
    job = JOBS[job_id]
    try:
        def progress(done, total, name):
            job.update(done=done, total=total, current=name)
        df, wind = run_pipeline(wind_csv, out_dir, progress=progress, **params)
        job["meta"] = {
            "winner": str(df.iloc[0]["airfoil"]),
            "winner_aep": float(df.iloc[0]["aep_kwh"]),
            "weibull_k": round(wind.weibull_k, 2),
            "weibull_c": round(wind.weibull_c, 2),
            "mean_speed": round(wind.mean_speed, 2),
            "has_report": (pathlib.Path(out_dir) / "report.html").exists(),
        }
        job["state"] = "done"
    except Exception:
        job["state"] = "error"
        job["error"] = traceback.format_exc()


@app.route("/run", methods=["POST"])
def run():
    f = request.form
    up = request.files.get("upload")
    if up and up.filename:
        fname = secure_filename(up.filename)
        dest = UPLOAD_DIR / fname
        up.save(dest)
        try:
            if "wind_speed_m_s" not in pd.read_csv(dest, nrows=0).columns:
                return render("Error", "<h1>Bad upload</h1><p>That CSV has no "
                              "<code>wind_speed_m_s</code> column. <a href='/'>Back</a></p>")
        except Exception as e:
            return render("Error", f"<h1>Bad upload</h1><p>{e}. <a href='/'>Back</a></p>")
        wind_csv = str(dest)
    else:
        wind_csv = str(APP_DIR / f["wind_csv"])

    airfoils, _ = parse_airfoil_specs(f.get("airfoils", ""))
    if not airfoils:
        return render("Error", "<h1>No airfoils</h1><p>Couldn't read any airfoil "
                      "names from your list. Enter names like <code>naca0018</code>, "
                      "<code>s1046</code>, or <code>sg6043-il</code>, one per line or "
                      "comma-separated. <a href='/'>Back</a></p>")
    ref_specs, _ = parse_airfoil_specs(f.get("reference", "naca0018"))
    reference = ref_specs[0] if ref_specs else "naca0018"

    # Pre-flight: load every geometry now (downloads + caches from
    # airfoiltools.com) so the run never starts with an airfoil that can't be
    # resolved. Failures are reported with suggestions, not as a mid-run crash.
    all_specs = list(dict.fromkeys(airfoils + [reference]))
    bad = []
    for spec in all_specs:
        try:
            get_airfoil(spec)
        except Exception as e:
            bad.append((spec, str(e)))
    if bad:
        items = "".join(f"<li><code>{s}</code> — {msg}</li>" for s, msg in bad)
        return render("Airfoil not found",
                      f"<h1>Some airfoils could not be loaded</h1>"
                      f"<p>Fix these and run again — nothing was started:</p>"
                      f"<ul>{items}</ul><p><a href='/'>&larr; Back</a></p>")

    rotor = Rotor(radius=float(f["radius"]), height=float(f["height"]),
                  n_blades=int(f["blades"]), chord=float(f["chord"]))
    params = dict(
        airfoils=airfoils or None,
        reference=reference,
        rotor=rotor,
        hub_height_m=float(f.get("hub_height", 10)),
        shear_exponent=float(f.get("shear", 0.14)),
    )

    job_id = uuid.uuid4().hex[:10]
    out_dir = RUNS_DIR / job_id
    JOBS[job_id] = dict(state="running", done=0, total=len(airfoils) or len(DEFAULT_CANDIDATES),
                        current="", error="", out_dir=str(out_dir), meta={})
    threading.Thread(target=_worker, args=(job_id, wind_csv, out_dir, params),
                     daemon=True).start()
    return redirect(url_for("job", job_id=job_id))


@app.route("/job/<job_id>")
def job(job_id):
    job = JOBS.get(job_id)
    if not job:
        abort(404)

    if job["state"] == "running":
        pct = int(100 * job["done"] / max(job["total"], 1))
        head = '<meta http-equiv="refresh" content="4">'
        body = f"""
<h1>Running&hellip;</h1>
<p>Evaluating airfoil {min(job['done'] + 1, job['total'])} of {job['total']}
 &mdash; <code>{job['current']}</code></p>
<div class="bar"><div style="width:{pct}%"></div></div>
<p class="note">This page refreshes itself every few seconds. Each airfoil is
~25 seconds. Leave it open.</p>"""
        return render("Running", body, head=head)

    if job["state"] == "error":
        body = f"<h1>Run failed</h1><pre>{job['error']}</pre><p><a href='/'>Back</a></p>"
        return render("Error", body)

    # done
    m = job["meta"]
    df = pd.read_csv(pathlib.Path(job["out_dir"]) / "airfoil_ranking.csv")
    rows = "\n".join(
        f"<tr><td>{r['rank']}</td><td>{r['airfoil']}</td><td>{r['aep_kwh']:.0f}</td>"
        f"<td>{r['cp_at_mean_wind']:.3f}</td><td>{r['cp_max']:.3f}</td>"
        f"<td>{r['tsr_at_mean_wind']:.2f}</td></tr>"
        for _, r in df.iterrows()
    )
    report_link = (f"<p><b><a href='{url_for('job_file', job_id=job_id, filename='report.html')}'>"
                   f"&#9656; Open the explainable report</a></b> "
                   f"(why {m['winner']} wins, with the physics).</p>"
                   if m.get("has_report") else "")
    def img(fn):
        return f"<img src='{url_for('job_file', job_id=job_id, filename=fn)}'>"
    body = f"""
<h1>Result: {m['winner']}</h1>
<p>Best airfoil for this site &mdash; <b>{m['winner_aep']:.0f} kWh/yr</b> aerodynamic AEP.
 Wind: Weibull k={m['weibull_k']}, c={m['weibull_c']} m/s (mean {m['mean_speed']} m/s).</p>
{report_link}
<h2>Ranking</h2>
<table><tr><th>#</th><th>Airfoil</th><th>AEP kWh/yr</th><th>Cp @ mean</th>
<th>Cp max</th><th>&lambda; opt</th></tr>{rows}</table>
<p class="note"><a href="{url_for('job_file', job_id=job_id, filename='airfoil_ranking.csv')}">
Download CSV</a></p>
<h2>Charts</h2>
{img('aep_ranking.png')}
{img('cp_vs_windspeed_top5.png')}
{img('wind_weibull.png')}
<p style="margin-top:2rem"><a href="/">&larr; New run</a></p>
<p class="note">DMST omits tip/strut losses, so absolute Cp is optimistic;
the ranking and the differences between airfoils are the trusted output.</p>"""
    return render(f"Result: {m['winner']}", body)


@app.route("/job/<job_id>/<path:filename>")
def job_file(job_id, filename):
    if job_id not in JOBS:
        abort(404)
    return send_from_directory(JOBS[job_id]["out_dir"], filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    print(f"VAWT Airfoil Selector — open http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
