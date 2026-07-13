# VAWT airfoil selection for London City Airport wind

Ranks candidate airfoils by annual energy production (AEP) for a small
H-rotor Darrieus VAWT under the observed 2025 wind climate at London City
Airport (Meteostat station EGLC0).

## Pipeline

```
observed hourly wind ──> Weibull fit (wind.py)
airfoil shape ─────────> NeuralFoil Cl/Cd, ±25°, 5 Reynolds numbers (polars.py)
                          └─> Viterna extrapolation to ±180°
polar ─────────────────> DMST rotor model → Cp(λ, V) (dmst.py)
Cp + Weibull ──────────> AEP per airfoil (aep.py) → ranking (run_ranking.py)
```

- **NeuralFoil** is a neural-network surrogate trained on XFOIL; it replaces
  direct XFOIL runs and accepts arbitrary shapes (needed for Phase 2 shape
  optimization).
- **Viterna extrapolation** extends polars to ±180° because VAWT blades sweep
  through deep stall every revolution at low tip-speed ratio.
- **DMST** (double multiple streamtube, Paraschivoiu) converts polars to rotor
  Cp. No tip/strut losses or dynamic stall model, so absolute Cp is optimistic
  by roughly 15–25%; relative ranking between airfoils is the trusted output.
- **AEP** assumes variable-speed operation tracking the optimal tip-speed ratio
  at each wind speed (MPPT), aerodynamic power only (no drivetrain losses),
  cut-in 2 m/s.

## Web app (local)

A minimal server-rendered site wraps the whole pipeline:

```bash
.venv/bin/python webapp.py     # then open http://127.0.0.1:5050
```

Pick a wind CSV (or upload one with a `wind_speed_m_s` column), set the rotor
geometry, list the airfoils to compare, and run.

**Naming airfoils.** You can type a bundled name (`naca0018`), an explicit
airfoiltools.com id (`sg6043-il`), or just a plain name — anything not bundled
is looked up automatically against the full airfoiltools.com catalogue, so
`s1046` → `s1046-il`, `eppler479` → `e479-il`, and `du06-w-200` →
`du06-w-200-dt` all resolve on their own. Full-name prefixes (`eppler`,
`wortmann`, `selig`, `gottingen`) are understood, and pasted display forms like
`DU 06-W-200` or `FX 63-137` (with the extra spaces and any trailing
thickness/author text) are cleaned up. Every airfoil's geometry is downloaded
and checked *before* a run starts; if a name can't be found you get an error
with a "did you mean…" suggestion instead of a mid-run crash. The run happens in the background; the status page
auto-refreshes until the ranking table, charts, and explainable report are
ready. Each run's outputs are kept under `runs/<id>/`. Port 5050 is the default
because macOS AirPlay Receiver occupies 5000; override with `PORT=8000`.

## Command line

```bash
.venv/bin/python run_ranking.py          # all 24 candidates (~10 min)
.venv/bin/python run_ranking.py --quick  # first 6, for a smoke test

# Any airfoil from airfoiltools.com (id from the page URL), a local Selig
# .dat file, or a bundled UIUC name — mix freely:
.venv/bin/python run_ranking.py --airfoils sg6043-il naca0018 airfoils/myfoil.dat

# Explainable report for the top of the ranking (winner vs reference):
.venv/bin/python run_report.py --top 3 --reference naca0018
```

Outputs land in `results/`: `airfoil_ranking.csv`, plots (AEP ranking,
Cp vs wind speed, Cp–λ curves, Weibull fit), and `report.html`.

## Explainability

`run_report.py` writes `results/report.html`, a self-contained page that walks
the causal chain with computed numbers at every link: wind distribution →
energy-weighted wind speed → blade Reynolds number → each airfoil's L/D at that
Reynolds number → rotor Cp → per-wind-speed-bin AEP. The narrative text is
generated from the same models that produced the ranking (nothing hand-written
per airfoil), so every claim in it is reproducible. Airfoiltools.com downloads
are cached as `.dat` files in `airfoils/`.

## Default rotor

R = 1 m, H = 2 m, 3 blades, chord 0.1 m (solidity 0.3), zero pitch. Change in
`run_ranking.py` via the `Rotor` dataclass. Blade Reynolds numbers at this site
fall around 4×10⁴ – 2×10⁵, which is why low-Re airfoil behaviour drives the
ranking.

## Wind data note

The observed EGLC0 dataset (mean 3.86 m/s, Weibull k≈2.0, c≈4.3 m/s) is used,
not the Open-Meteo reanalysis (mean ~2.7 m/s), per the cross-check in the
top-level README. Speeds are 10 m anemometer values; pass `hub_height_m` /
`shear_exponent` to `load_wind_resource` to extrapolate to a different hub
height.

## Phase 2 (planned)

CST/Kulfan shape parameterization → NeuralFoil evaluation → genetic-algorithm
search maximizing the same Weibull-weighted AEP objective, seeded by the Phase 1
winners and validated against XFOIL on the final candidates.
