"""Phase 1: rank candidate airfoils by site-specific AEP for a small VAWT
at London City Airport, using observed EGLC0 wind data.

Usage:  .venv/bin/python run_ranking.py [--quick]
Outputs: results/airfoil_ranking.csv, results/*.png
"""

import argparse
import pathlib
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vawt_airfoil.aep import evaluate_airfoil
from vawt_airfoil.airfoils import get_airfoil
from vawt_airfoil.dmst import Rotor, cp_curve
from vawt_airfoil.polars import build_polar
from vawt_airfoil.wind import load_wind_resource

WIND_CSV = "data/london_city_airport_EGLC0_wind_2025_hourly_observed.csv"

# Symmetric NACAs (classic VAWT sections), cambered NACAs, and low-Reynolds
# airfoils suited to Re ~ 5e4..3e5. All resolve in the bundled UIUC database.
CANDIDATES = [
    "naca0012", "naca0015", "naca0018", "naca0021",
    "naca2412", "naca2415", "naca4412", "naca4415", "naca6412",
    "sd7062", "sd7037", "sd7032",
    "sg6040", "sg6041", "sg6042", "sg6043",
    "e387", "e423", "s1223", "fx63137",
    "ah79100b", "goe417a", "clarky", "mh114",
]

RE_GRID = np.array([3e4, 6e4, 1e5, 2e5, 4e5])

# Chart colors (validated categorical palette, light mode)
C1, C2, C3, C4, C5 = "#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7"
INK, MUTED, GRID = "#1a1a2e", "#6b6b7b", "#e4e4ec"


def style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="first 6 airfoils only")
    ap.add_argument("--airfoils", nargs="+", default=None, metavar="SPEC",
                    help="override candidates: UIUC names (naca0018), "
                         "airfoiltools.com ids (sg6043-il), or .dat file paths")
    args = ap.parse_args()

    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)

    wind = load_wind_resource(WIND_CSV)
    print(f"Wind: Weibull k={wind.weibull_k:.2f}, c={wind.weibull_c:.2f} m/s, "
          f"mean={wind.mean_speed:.2f} m/s ({wind.n_hours} h observed)")

    rotor = Rotor()  # R=1 m, H=2 m, 3 blades, c=0.1 m -> solidity 0.3
    print(f"Rotor: R={rotor.radius} m, H={rotor.height} m, N={rotor.n_blades}, "
          f"chord={rotor.chord} m, solidity={rotor.solidity:.2f}")

    names = args.airfoils or (CANDIDATES[:6] if args.quick else CANDIDATES)
    results, polars = [], {}
    for i, name in enumerate(names):
        t0 = time.time()
        polar = build_polar(get_airfoil(name), RE_GRID)
        res = evaluate_airfoil(polar, rotor, wind)
        polars[polar.name] = polar  # keyed by resolved name, matching res["airfoil"]
        results.append(res)
        print(f"[{i+1}/{len(names)}] {name}: AEP={res['aep_kwh']:.0f} kWh/yr, "
              f"Cp@mean={res['cp_at_mean']:.3f}  ({time.time()-t0:.0f}s)")

    df = pd.DataFrame([
        {"airfoil": r["airfoil"], "aep_kwh": round(r["aep_kwh"], 1),
         "cp_at_mean_wind": round(r["cp_at_mean"], 4),
         "cp_max": round(r["cp_max"], 4),
         "tsr_at_mean_wind": round(float(np.interp(wind.mean_speed, r["v_mid"], r["tsr"])), 2)}
        for r in results
    ]).sort_values("aep_kwh", ascending=False).reset_index(drop=True)
    df.index += 1
    df.to_csv(out / "airfoil_ranking.csv", index_label="rank")
    print("\n" + df.to_string())

    # --- Plot 1: AEP ranking (single measure -> one hue) ---
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(df) + 1.5))
    dfp = df.iloc[::-1]
    ax.barh(dfp["airfoil"], dfp["aep_kwh"], color=C1, height=0.62)
    ax.set_xlabel("AEP (kWh/yr, aerodynamic)", color=MUTED, fontsize=9)
    ax.set_title("Site-specific AEP by airfoil — London City Airport 2025, "
                 f"2×{rotor.height} m H-rotor VAWT", fontsize=10, color=INK, loc="left")
    style_ax(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out / "aep_ranking.png", dpi=160)

    # --- Plot 2: Cp vs V for top 5 ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    top5 = df.head(5)["airfoil"].tolist()
    colors = [C1, C2, C3, C4, C5]
    for name, col in zip(top5, colors):
        r = next(x for x in results if x["airfoil"] == name)
        ax.plot(r["v_mid"], r["cp"], color=col, linewidth=2, label=name)
        ax.annotate(name, (r["v_mid"][-1], r["cp"][-1]), color=col,
                    fontsize=8, xytext=(4, 0), textcoords="offset points", va="center")
    ax.axvline(wind.mean_speed, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(f"site mean {wind.mean_speed:.1f} m/s", (wind.mean_speed, 0.02),
                color=MUTED, fontsize=8, xytext=(5, 0), textcoords="offset points")
    ax.set_xlabel("Wind speed (m/s)", color=MUTED, fontsize=9)
    ax.set_ylabel("Cp (optimal TSR)", color=MUTED, fontsize=9)
    ax.set_title("Power coefficient vs wind speed — top 5 airfoils",
                 fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(out / "cp_vs_windspeed_top5.png", dpi=160)

    # --- Plot 3: wind resource (histogram + Weibull fit) ---
    hourly = pd.read_csv(WIND_CSV)["wind_speed_m_s"].dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(0, hourly.max() + 0.5, 0.5)
    ax.hist(hourly, bins=bins, density=True, color=GRID, edgecolor="white")
    vv = np.linspace(0.01, hourly.max(), 300)
    ax.plot(vv, wind.pdf(vv), color=C1, linewidth=2,
            label=f"Weibull fit  k={wind.weibull_k:.2f}, c={wind.weibull_c:.2f} m/s")
    ax.set_xlabel("Wind speed (m/s)", color=MUTED, fontsize=9)
    ax.set_ylabel("Probability density", color=MUTED, fontsize=9)
    ax.set_title("Observed hourly wind speeds, EGLC0 2025", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(out / "wind_weibull.png", dpi=160)

    # --- Plot 4: Cp(TSR) at mean wind for top 3 ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, col in zip(df.head(3)["airfoil"], colors):
        tsr, cp = cp_curve(wind.mean_speed, rotor, polars[name])
        ax.plot(tsr, cp, color=col, linewidth=2, label=name)
    ax.set_xlabel("Tip-speed ratio λ", color=MUTED, fontsize=9)
    ax.set_ylabel(f"Cp at {wind.mean_speed:.1f} m/s", color=MUTED, fontsize=9)
    ax.set_title("Cp–λ at site mean wind speed — top 3 airfoils",
                 fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(out / "cp_lambda_top3.png", dpi=160)

    print(f"\nSaved: {out}/airfoil_ranking.csv and 4 plots")


if __name__ == "__main__":
    main()
