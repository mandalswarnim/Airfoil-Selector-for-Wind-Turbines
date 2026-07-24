"""Gradio front-end for the VAWT airfoil-selection pipeline.

This is the Hugging Face Spaces entry point (free Gradio SDK). It is a thin UI
over the exact same engine the CLI and the Flask app use — every calculation
lives in the `vawt_airfoil` package; nothing physical is re-implemented here.

Run locally:   python app.py    (needs `pip install gradio` on top of requirements)
On Spaces:     HF runs `python app.py` automatically.
"""

import glob
import os
import pathlib
import re
import uuid

import pandas as pd
import gradio as gr

from vawt_airfoil.airfoils import get_airfoil
from vawt_airfoil.dmst import Rotor
from vawt_airfoil.pipeline import DEFAULT_CANDIDATES, run_pipeline

APP_DIR = pathlib.Path(__file__).parent
RUNS_DIR = APP_DIR / "runs"
RUNS_DIR.mkdir(exist_ok=True)


# ── Airfoil-list parsing (kept identical to the Flask app) ──────────────────
# A valid airfoil token starts with a letter and contains a digit, with an
# optional "-source" suffix (naca0018, s1046, sg6043-il). This lets us drop
# junk when someone pastes a full display name like "S1046 17% (Danny Howell)".
_AIRFOIL_TOKEN = re.compile(r"^[A-Za-z][A-Za-z0-9]*\d[A-Za-z0-9]*(-[A-Za-z0-9]+)*$")


def parse_airfoil_specs(text):
    """Turn free-form input into a clean list of airfoil specs.

    Entries may be separated by commas or newlines; within an entry, extra
    words (thickness, author, description) are ignored. A .dat path is kept
    whole. Returns (specs, dropped_tokens).
    """
    specs, dropped = [], []
    for entry in re.split(r"[,\n]", text or ""):
        entry = entry.strip()
        if not entry:
            continue
        if entry.lower().endswith(".dat"):
            specs.append(entry)
            continue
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
    seen, out = set(), []
    for s in specs:
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out, dropped


def find_wind_csvs():
    """Relative paths of bundled CSVs under data/ that carry wind_speed_m_s."""
    found = []
    for p in sorted(glob.glob(str(APP_DIR / "data" / "*.csv"))):
        try:
            if "wind_speed_m_s" in pd.read_csv(p, nrows=0).columns:
                found.append(os.path.relpath(p, APP_DIR))
        except Exception:
            pass
    return found


WIND_CSVS = find_wind_csvs()
DEFAULT_CSV = next((c for c in WIND_CSVS if "EGLC0" in c and "hourly" in c),
                   WIND_CSVS[0] if WIND_CSVS else None)


def rank(wind_choice, upload, hub_height, shear, radius, height, blades, chord,
         airfoils_text, reference, progress=gr.Progress()):
    """Run the ranking pipeline and return UI-ready outputs.

    Raises gr.Error for user-fixable problems (bad upload, unknown airfoils) so
    they surface as a clean red banner rather than a stack trace.
    """
    # 1. Resolve the wind CSV: an upload wins over the bundled dropdown choice.
    if upload is not None:
        wind_csv = upload if isinstance(upload, str) else upload.name
        try:
            if "wind_speed_m_s" not in pd.read_csv(wind_csv, nrows=0).columns:
                raise gr.Error("That CSV has no `wind_speed_m_s` column.")
        except gr.Error:
            raise
        except Exception as e:
            raise gr.Error(f"Could not read the uploaded CSV: {e}")
    elif wind_choice:
        wind_csv = str(APP_DIR / wind_choice)
    else:
        raise gr.Error("Pick a bundled wind file or upload your own CSV.")

    # 2. Parse the airfoil list and the reference.
    specs, _ = parse_airfoil_specs(airfoils_text)
    if not specs:
        raise gr.Error("No airfoil names recognised. Try e.g. `naca0018`, "
                       "`s1046`, `sg6043-il` — space- or comma-separated.")
    ref_specs, _ = parse_airfoil_specs(reference or "naca0018")
    reference = ref_specs[0] if ref_specs else "naca0018"

    # 3. Pre-flight: resolve every geometry now (downloads + caches from
    #    airfoiltools.com) so a run never dies half-way on a bad name.
    bad = []
    for spec in dict.fromkeys(specs + [reference]):
        try:
            get_airfoil(spec)
        except Exception as e:
            bad.append(f"`{spec}` — {e}")
    if bad:
        raise gr.Error("Some airfoils could not be loaded (nothing was run): "
                       + "; ".join(bad))

    rotor = Rotor(radius=float(radius), height=float(height),
                  n_blades=int(blades), chord=float(chord))

    out_dir = RUNS_DIR / uuid.uuid4().hex[:10]

    def _progress(done, total, name):
        progress(done / max(total, 1),
                 desc=f"Evaluating {name} ({done}/{total})")

    df, wind = run_pipeline(
        wind_csv, out_dir,
        airfoils=specs, reference=reference, rotor=rotor,
        hub_height_m=float(hub_height), shear_exponent=float(shear),
        progress=_progress,
    )

    winner = str(df.iloc[0]["airfoil"])
    summary = (
        f"## 🏆 Best airfoil: **{winner}**\n\n"
        f"**{df.iloc[0]['aep_kwh']:.0f} kWh/yr** aerodynamic AEP for this site "
        f"and rotor.\n\n"
        f"Wind resource: Weibull *k* = {wind.weibull_k:.2f}, "
        f"*c* = {wind.weibull_c:.2f} m/s (mean {wind.mean_speed:.2f} m/s).\n\n"
        f"*DMST omits tip/strut losses, so absolute Cₚ is optimistic; the "
        f"ranking and the gaps between airfoils are the trusted output.*"
    )

    table = df.reset_index().rename(columns={
        "index": "rank", "airfoil": "airfoil", "aep_kwh": "AEP kWh/yr",
        "cp_at_mean_wind": "Cp @ mean", "cp_max": "Cp max",
        "tsr_at_mean_wind": "λ opt",
    })

    images = [str(out_dir / fn) for fn in
              ("aep_ranking.png", "cp_vs_windspeed_top5.png", "wind_weibull.png")
              if (out_dir / fn).exists()]

    csv_path = out_dir / "airfoil_ranking.csv"
    report_path = out_dir / "report.html"
    return (
        summary,
        table,
        images,
        str(csv_path) if csv_path.exists() else None,
        str(report_path) if report_path.exists() else None,
    )


INTRO = """# 🌀 Airfoil Selector for Wind Turbines

Ranks airfoils by **site-specific annual energy production (AEP)** for a small
vertical-axis (H-rotor) wind turbine, and explains *why* the winner wins.

Pipeline: wind data → Weibull fit → NeuralFoil polars → DMST rotor model → AEP.

The reference site is **London City Airport** (observed 2025 wind), a low-wind
urban location, but any hourly wind CSV with a `wind_speed_m_s` column works.

> A full 24-airfoil run takes a few minutes on the free CPU — each airfoil is
> ~10–25 s. Leave the tab open; the progress bar updates live.
"""

with gr.Blocks(title="VAWT Airfoil Selector", theme=gr.themes.Soft()) as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### 1. Wind data")
                wind_choice = gr.Dropdown(
                    choices=WIND_CSVS, value=DEFAULT_CSV,
                    label="Bundled wind file")
                upload = gr.File(
                    label="…or upload a CSV (needs a wind_speed_m_s column)",
                    file_types=[".csv"])
                with gr.Row():
                    hub_height = gr.Number(value=10, label="Hub height (m)")
                    shear = gr.Number(value=0.14, label="Shear exponent")
            with gr.Group():
                gr.Markdown("### 2. Rotor")
                with gr.Row():
                    radius = gr.Number(value=1.0, label="Radius (m)")
                    height = gr.Number(value=2.0, label="Height (m)")
                with gr.Row():
                    blades = gr.Number(value=3, precision=0, label="Blades")
                    chord = gr.Number(value=0.10, label="Chord (m)")
            with gr.Group():
                gr.Markdown("### 3. Airfoils to compare")
                airfoils_text = gr.Textbox(
                    value=" ".join(DEFAULT_CANDIDATES), lines=4,
                    label="Names — bundled (naca0018), airfoiltools.com ids "
                          "(sg6043-il), or .dat paths")
                reference = gr.Textbox(
                    value="naca0018", label="Reference (baseline for the explanation)")
            run_btn = gr.Button("Run ranking", variant="primary")
        with gr.Column(scale=1):
            summary = gr.Markdown()
            table = gr.Dataframe(label="Ranking", interactive=False, wrap=True)
            gallery = gr.Gallery(label="Charts", columns=1, height="auto")
            csv_file = gr.File(label="Download ranking CSV")
            report_file = gr.File(label="Explainable report (report.html)")

    run_btn.click(
        rank,
        inputs=[wind_choice, upload, hub_height, shear, radius, height,
                blades, chord, airfoils_text, reference],
        outputs=[summary, table, gallery, csv_file, report_file],
    )

if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        allowed_paths=[str(RUNS_DIR)],
    )
