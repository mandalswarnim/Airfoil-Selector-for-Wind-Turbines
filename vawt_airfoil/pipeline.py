"""One entry point that runs the whole ranking + report pipeline.

Shared by the command line (run_ranking.py) and the web app (webapp.py) so
there is a single source of truth for how a ranking is produced.
"""

import pathlib

import matplotlib
matplotlib.use("Agg")  # headless: no display needed on a server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .aep import evaluate_airfoil
from .airfoils import get_airfoil
from .dmst import Rotor, cp_curve
from .explain import write_report
from .polars import build_polar
from .wind import load_wind_resource

RE_GRID = np.array([3e4, 6e4, 1e5, 2e5, 4e5])

# Default candidate set (all resolve in the bundled UIUC database).
DEFAULT_CANDIDATES = [
    "naca0012", "naca0015", "naca0018", "naca0021",
    "naca2412", "naca2415", "naca4412", "naca4415", "naca6412",
    "sd7062", "sd7037", "sd7032",
    "sg6040", "sg6041", "sg6042", "sg6043",
    "e387", "e423", "s1223", "fx63137",
    "ah79100b", "goe417a", "clarky", "mh114",
]

C1, C2, C3, C4, C5 = "#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7"
INK, MUTED, GRID = "#1a1a2e", "#6b6b7b", "#e4e4ec"
COLORS = [C1, C2, C3, C4, C5]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plots(out, df, results, wind, rotor, polars, wind_csv):
    dfp = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(df) + 1.5))
    ax.barh(dfp["airfoil"], dfp["aep_kwh"], color=C1, height=0.62)
    ax.set_xlabel("AEP (kWh/yr, aerodynamic)", color=MUTED, fontsize=9)
    ax.set_title(f"Site-specific AEP by airfoil — {rotor.height} m H-rotor VAWT",
                 fontsize=10, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out / "aep_ranking.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    top5 = df.head(5)["airfoil"].tolist()
    for name, col in zip(top5, COLORS):
        r = next(x for x in results if x["airfoil"] == name)
        ax.plot(r["v_mid"], r["cp"], color=col, linewidth=2, label=name)
    ax.axvline(wind.mean_speed, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xlabel("Wind speed (m/s)", color=MUTED, fontsize=9)
    ax.set_ylabel("Cp (optimal TSR)", color=MUTED, fontsize=9)
    ax.set_title("Power coefficient vs wind speed — top 5", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "cp_vs_windspeed_top5.png", dpi=160)
    plt.close(fig)

    hourly = pd.read_csv(wind_csv)["wind_speed_m_s"].dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(0, hourly.max() + 0.5, 0.5)
    ax.hist(hourly, bins=bins, density=True, color=GRID, edgecolor="white")
    vv = np.linspace(0.01, hourly.max(), 300)
    ax.plot(vv, wind.pdf(vv), color=C1, linewidth=2,
            label=f"Weibull k={wind.weibull_k:.2f}, c={wind.weibull_c:.2f} m/s")
    ax.set_xlabel("Wind speed (m/s)", color=MUTED, fontsize=9)
    ax.set_ylabel("Probability density", color=MUTED, fontsize=9)
    ax.set_title("Observed hourly wind speeds", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "wind_weibull.png", dpi=160)
    plt.close(fig)


def run_pipeline(wind_csv, out_dir, airfoils=None, reference="naca0018",
                 rotor=None, hub_height_m=10.0, shear_exponent=0.14,
                 report_top=3, progress=None):
    """Run the full ranking + report. Returns the ranking DataFrame.

    progress(done, total, name): optional callback for a live status page.
    Writes airfoil_ranking.csv, plots, and report.html into out_dir.
    """
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rotor = rotor or Rotor()
    specs = airfoils or DEFAULT_CANDIDATES

    wind = load_wind_resource(wind_csv, hub_height_m=hub_height_m,
                              shear_exponent=shear_exponent)

    # Make sure the reference airfoil is evaluated even if not in the list.
    eval_specs = list(dict.fromkeys(specs + [reference]))

    # Everything is keyed by the user's spec (e.g. "eppler479"), never the
    # airfoil's display name, so identities stay stable across every stage.
    airfoils, polars, results = {}, {}, {}
    for i, spec in enumerate(eval_specs):
        if progress:
            progress(i, len(eval_specs), spec)
        af = get_airfoil(spec)
        af.name = spec
        polar = build_polar(af, RE_GRID)
        polar.name = spec
        res = evaluate_airfoil(polar, rotor, wind)
        res["airfoil"] = spec
        airfoils[spec], polars[spec], results[spec] = af, polar, res
    if progress:
        progress(len(eval_specs), len(eval_specs), "done")

    # Rank only the requested airfoils (the reference counts only if listed).
    ranked = [results[s] for s in specs]
    df = pd.DataFrame([
        {"airfoil": r["airfoil"], "aep_kwh": round(r["aep_kwh"], 1),
         "cp_at_mean_wind": round(r["cp_at_mean"], 4),
         "cp_max": round(r["cp_max"], 4),
         "tsr_at_mean_wind": round(float(np.interp(wind.mean_speed, r["v_mid"], r["tsr"])), 2)}
        for r in ranked
    ]).sort_values("aep_kwh", ascending=False).reset_index(drop=True)
    df.index += 1
    df.to_csv(out / "airfoil_ranking.csv", index_label="rank")

    _plots(out, df, ranked, wind, rotor, polars, wind_csv)

    # Explainable report: top-N winners + the reference, reference last.
    report_specs = [s for s in df.head(report_top)["airfoil"].tolist() if s != reference]
    report_specs.append(reference)
    if len(report_specs) >= 2:
        write_report(out / "report.html", wind, rotor, df,
                     [airfoils[s] for s in report_specs],
                     [polars[s] for s in report_specs],
                     [results[s] for s in report_specs])

    return df, wind
