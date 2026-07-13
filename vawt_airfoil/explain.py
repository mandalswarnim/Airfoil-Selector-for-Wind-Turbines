"""Explainability: turn the ranking into a physical why.

The causal chain the report walks through, with computed numbers at each link:

  site wind distribution -> which wind speeds carry the annual energy
  -> blade Reynolds number at those speeds
  -> each airfoil's lift-to-drag behaviour at that Reynolds number
  -> rotor Cp -> Weibull-weighted AEP -> ranking

Everything in the narrative is computed from the same models that produced
the ranking; nothing is hand-written per airfoil.
"""

import base64
import io
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from .dmst import Rotor, cp_curve
from .polars import NU_AIR, Polar

C1, C2, C3, C4, C5 = "#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7"
INK, MUTED, GRID = "#1a1a2e", "#6b6b7b", "#e4e4ec"
COLORS = [C1, C2, C3, C4, C5]


@dataclass
class AirfoilFacts:
    name: str
    thickness: float       # t/c
    camber: float          # max camber /c
    ld_max: float          # best L/D at the energy-dominant Re
    alpha_ld_max: float    # deg
    cl_max: float
    alpha_stall: float     # deg
    cp_at_mean: float
    tsr_opt: float
    aep_kwh: float


def energy_weighted_speed(v_mid, hours):
    """Wind speed that carries the annual energy (v^3-weighted mean)."""
    w = hours * v_mid**3
    return float(np.sum(v_mid * w) / np.sum(w))


def compute_facts(airfoil, polar: Polar, result, rotor: Rotor, re_star) -> AirfoilFacts:
    alphas = np.arange(-5.0, 20.1, 0.5)
    cl, cd = polar.cl_cd(alphas, np.full_like(alphas, re_star))
    ld = cl / cd
    i = int(np.argmax(ld))
    j = int(np.argmax(cl))
    v_mid, cp, tsr = result["v_mid"], result["cp"], result["tsr"]
    k = int(np.argmax(cp))
    return AirfoilFacts(
        name=polar.name,
        thickness=float(airfoil.max_thickness()),
        camber=float(airfoil.max_camber()),
        ld_max=float(ld[i]),
        alpha_ld_max=float(alphas[i]),
        cl_max=float(cl[j]),
        alpha_stall=float(alphas[j]),
        cp_at_mean=result["cp_at_mean"],
        tsr_opt=float(tsr[k]),
        aep_kwh=result["aep_kwh"],
    )


def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plot_energy_distribution(wind, v_mid, hours):
    energy = hours * 0.5 * 1.225 * v_mid**3 / 1000.0  # per-m^2 kWh proxy
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(v_mid, 100 * energy / energy.sum(), width=0.42, color=C1)
    ax.axvline(wind.mean_speed, color=MUTED, linestyle="--", linewidth=1)
    ax.annotate(f"mean wind {wind.mean_speed:.1f} m/s", (wind.mean_speed, ax.get_ylim()[1] * 0.9),
                color=MUTED, fontsize=8, xytext=(5, 0), textcoords="offset points")
    ax.set_xlabel("Wind speed (m/s)", color=MUTED, fontsize=9)
    ax.set_ylabel("% of annual wind energy", color=MUTED, fontsize=9)
    _style(ax)
    return _fig_to_b64(fig)


def _plot_geometry(airfoils):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for af, col in zip(airfoils, COLORS):
        xy = af.coordinates
        ax.plot(xy[:, 0], xy[:, 1], color=col, linewidth=1.8, label=af.name)
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax)
    ax.grid(visible=False)
    ax.set_yticks([])
    return _fig_to_b64(fig)


def _plot_ld(polars, re_star):
    alphas = np.arange(-5.0, 20.1, 0.5)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for polar, col in zip(polars, COLORS):
        cl, cd = polar.cl_cd(alphas, np.full_like(alphas, re_star))
        ax.plot(alphas, cl / cd, color=col, linewidth=2, label=polar.name)
    ax.set_xlabel("Angle of attack (deg)", color=MUTED, fontsize=9)
    ax.set_ylabel(f"L/D at Re = {re_star:.0e}", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    return _fig_to_b64(fig)


def _plot_cp_lambda(polars, rotor, v):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for polar, col in zip(polars, COLORS):
        tsr, cp = cp_curve(v, rotor, polar)
        ax.plot(tsr, cp, color=col, linewidth=2, label=polar.name)
    ax.set_xlabel("Tip-speed ratio λ", color=MUTED, fontsize=9)
    ax.set_ylabel(f"Cp at {v:.1f} m/s", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    return _fig_to_b64(fig)


def _plot_aep_bins(results, rotor):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    n = len(results)
    width = 0.42 / n * 2
    for m, (r, col) in enumerate(zip(results, COLORS)):
        p = r["cp"] * 0.5 * 1.225 * rotor.swept_area * r["v_mid"]**3
        e = p * r["hours"] / 1000.0
        ax.bar(r["v_mid"] + (m - (n - 1) / 2) * width, e, width=width * 0.92,
               color=col, label=r["airfoil"])
    ax.set_xlabel("Wind speed (m/s)", color=MUTED, fontsize=9)
    ax.set_ylabel("Energy per bin (kWh/yr)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    return _fig_to_b64(fig)


def _narrative(facts, wind, rotor, v_e, re_star, results):
    """Generate the computed explanation text. facts[0] is the winner."""
    w, ref = facts[0], facts[-1]
    r_w, r_ref = results[0], results[-1]

    # Where does the winner's AEP advantage come from, by wind-speed band?
    def bin_energy(r):
        return r["cp"] * 0.5 * 1.225 * rotor.swept_area * r["v_mid"]**3 * r["hours"] / 1000.0

    delta = bin_energy(r_w) - bin_energy(r_ref)
    v_mid = r_w["v_mid"]
    low = float(delta[v_mid <= 6.0].sum())
    total = float(delta.sum())
    low_share = 100.0 * low / total if abs(total) > 1e-9 else 0.0

    paras = [
        f"At this site the mean wind speed is {wind.mean_speed:.1f} m/s, but energy scales "
        f"with the cube of speed: the energy-weighted wind speed is {v_e:.1f} m/s. "
        f"At that speed, with the rotor running near its optimal tip-speed ratio "
        f"(λ ≈ {w.tsr_opt:.1f}), the blade sees a relative flow that puts its chord "
        f"Reynolds number around {re_star:.1e}. Airfoil ranking at this site is therefore "
        f"decided by low-Reynolds-number behaviour, not by textbook high-Re performance.",

        f"<b>{w.name}</b> ranks first with {w.aep_kwh:.0f} kWh/yr. At Re ≈ {re_star:.1e} "
        f"its best lift-to-drag ratio is {w.ld_max:.0f} (at α = {w.alpha_ld_max:.1f}°), "
        f"versus {ref.ld_max:.0f} for the reference {ref.name}. Higher L/D directly raises "
        f"the tangential (torque-producing) force component on every blade pass, which is "
        f"why its power coefficient at the mean wind speed is {w.cp_at_mean:.3f} "
        f"against {ref.cp_at_mean:.3f} for {ref.name}.",

        f"Its maximum lift coefficient at this Reynolds number is {w.cl_max:.2f}, reached "
        f"at α ≈ {w.alpha_stall:.0f}°. A VAWT blade's angle of attack oscillates every "
        f"revolution — roughly ±{np.degrees(np.arcsin(1.0 / max(w.tsr_opt, 1.01))):.0f}° at "
        f"λ = {w.tsr_opt:.1f} — so tolerance to high α before stall matters as much as "
        f"peak L/D. Geometry: {100 * w.thickness:.1f}% thick with "
        f"{100 * w.camber:.1f}% camber (reference {ref.name}: {100 * ref.thickness:.1f}% "
        f"thick, {100 * ref.camber:.1f}% camber).",

        f"Compared with {ref.name}, the winner gains {total:.0f} kWh/yr. "
        + (
            f"All of that advantage (and more — it gives {low - total:.0f} kWh/yr back at "
            f"higher speeds) is earned at wind speeds of 6 m/s and below"
            if low_share > 100.0 else
            f"{low_share:.0f}% of that advantage is earned at wind speeds of 6 m/s and below"
        )
        + " — the speeds this site actually delivers. That is the sense in which the choice is "
        f"site-specific: a different wind distribution would weight the bins differently "
        f"and can produce a different winner.",
    ]
    return paras


def write_report(path, wind, rotor, ranking_df, airfoils, polars, results,
                 site_name="London City Airport (EGLC0), 2025"):
    """Write a self-contained explainable HTML report.

    airfoils/polars/results: winner-first list, reference airfoil last.
    """
    v_mid, hours = results[0]["v_mid"], results[0]["hours"]
    v_e = energy_weighted_speed(v_mid, hours)
    re_star = results[0]["tsr"][int(np.argmax(results[0]["cp"]))] * v_e * rotor.chord / NU_AIR
    re_star = float(10 ** round(np.log10(re_star), 1))

    facts = [compute_facts(af, po, re, rotor, re_star)
             for af, po, re in zip(airfoils, polars, results)]
    paras = _narrative(facts, wind, rotor, v_e, re_star, results)

    imgs = {
        "energy": _plot_energy_distribution(wind, v_mid, hours),
        "geometry": _plot_geometry(airfoils),
        "ld": _plot_ld(polars, re_star),
        "cp": _plot_cp_lambda(polars, rotor, wind.mean_speed),
        "bins": _plot_aep_bins(results, rotor),
    }

    rank_rows = "\n".join(
        f"<tr><td>{i}</td><td>{r.airfoil}</td><td>{r.aep_kwh:.0f}</td>"
        f"<td>{r.cp_at_mean_wind:.3f}</td><td>{r.cp_max:.3f}</td></tr>"
        for i, r in ranking_df.iterrows()
    )
    para_html = "\n".join(f"<p>{p}</p>" for p in paras)

    html = f"""<meta charset="utf-8">
<title>Airfoil selection — explainable report</title>
<style>
 body {{ font: 15px/1.55 -apple-system, system-ui, sans-serif; color: {INK};
        max-width: 780px; margin: 2rem auto; padding: 0 1rem; }}
 h1 {{ font-size: 1.4rem; }} h2 {{ font-size: 1.1rem; margin-top: 2rem; }}
 img {{ max-width: 100%; }}
 table {{ border-collapse: collapse; font-size: 0.9rem; }}
 td, th {{ padding: 4px 12px; border-bottom: 1px solid {GRID}; text-align: left; }}
 .muted {{ color: {MUTED}; font-size: 0.85rem; }}
</style>
<h1>Best airfoil for a small VAWT — {site_name}</h1>
<p class="muted">Rotor: R={rotor.radius} m, H={rotor.height} m, {rotor.n_blades} blades,
chord {rotor.chord} m (solidity {rotor.solidity:.2f}). Method: observed-wind Weibull fit
→ NeuralFoil polars (XFOIL-trained neural surrogate) → Viterna ±180° → DMST rotor model
→ Weibull-weighted AEP. DMST omits tip/strut losses, so absolute figures are optimistic;
rankings and differences are the trusted output.</p>

<h2>1 — What the wind actually delivers</h2>
<p>Weibull fit to {wind.n_hours} observed hours: k = {wind.weibull_k:.2f},
c = {wind.weibull_c:.2f} m/s (mean {wind.mean_speed:.2f} m/s).</p>
<img src="data:image/png;base64,{imgs['energy']}">

<h2>2 — Ranking</h2>
<table><tr><th>#</th><th>Airfoil</th><th>AEP kWh/yr</th><th>Cp @ mean wind</th>
<th>Cp max</th></tr>{rank_rows}</table>

<h2>3 — Why the winner wins</h2>
{para_html}

<h2>4 — Evidence</h2>
<p class="muted">Shapes compared (winner first, reference last):</p>
<img src="data:image/png;base64,{imgs['geometry']}">
<p class="muted">Lift-to-drag ratio at the energy-dominant Reynolds number:</p>
<img src="data:image/png;base64,{imgs['ld']}">
<p class="muted">Rotor power coefficient vs tip-speed ratio at the site mean wind:</p>
<img src="data:image/png;base64,{imgs['cp']}">
<p class="muted">Where the annual energy is earned, by wind-speed bin:</p>
<img src="data:image/png;base64,{imgs['bins']}">
"""
    with open(path, "w") as f:
        f.write(html)
