---
title: VAWT Airfoil Selector
emoji: 🌀
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
---

# Airfoil Selector for Wind Turbines

Given a site's real wind data, this tool ranks candidate airfoils by how much
**annual energy** a small vertical-axis wind turbine (VAWT) would produce with
each one — and explains *why* the winner wins, in physical terms. The "best"
airfoil is genuinely site-specific: a windier site or a different rotor can
change the answer.

The reference site here is **London City Airport** (observed 2025 wind), a
low-wind urban location, but any hourly wind CSV works.

![AEP ranking example](docs/aep_ranking.png)

---

## Quick start

```bash
# 1. Create the environment (Python 3.11+)
python3 -m venv .venv
.venv/bin/pip install neuralfoil aerosandbox numpy scipy pandas matplotlib flask

# 2. Run the web app
.venv/bin/python webapp.py
#    then open http://127.0.0.1:5050
```

On the web page you: choose a wind file (or upload your own), set the rotor
geometry, list the airfoils to compare, and press **Run**. A run happens in the
background with an auto-refreshing progress bar; when it finishes you get a
ranking table, charts, and a link to an explainable report.

> Port is **5050**, not 5000 — macOS AirPlay Receiver occupies 5000. Override
> with `PORT=8000 .venv/bin/python webapp.py`.

### Command line (optional)

```bash
.venv/bin/python run_ranking.py                       # default 24-airfoil set
.venv/bin/python run_ranking.py --airfoils s1046 naca0018 sg6043-il
.venv/bin/python run_report.py --top 3 --reference naca0018
```

---

## Naming airfoils

You can enter airfoils three ways, mixed freely:

| You type | What happens |
|----------|--------------|
| `naca0018` | Loaded from the bundled airfoil database |
| `s1046`, `eppler479`, `du06-w-200` | Looked up automatically on **airfoiltools.com** and downloaded |
| `sg6043-il` | Used directly as an airfoiltools.com id |
| `airfoils/mine.dat` | Loaded from a local Selig `.dat` file |

Full-name prefixes (`eppler`, `wortmann`, `selig`, `gottingen`) are understood,
and pasted display forms like `DU 06-W-200 (VAWT airfoil)` are cleaned up
automatically. Every airfoil's geometry is downloaded and checked *before* a run
starts, so a misspelled name fails immediately with a "did you mean…" hint
instead of crashing mid-run. Downloads are cached in `airfoils/`.

---

## How it works

The calculation is a five-stage chain; each stage is one module in
`vawt_airfoil/` (see `vawt_airfoil/README.md` for details):

1. **Wind → statistics** (`wind.py`) — fit a Weibull distribution to the hourly
   wind data. London City: shape *k* ≈ 2.0, scale *c* ≈ 4.3 m/s, mean 3.9 m/s.
2. **Shape → aerodynamics** (`polars.py`, `airfoils.py`) — get lift/drag from
   **NeuralFoil** (a neural network trained on XFOIL), then extend the curves to
   ±180° with the Viterna method (a VAWT blade stalls every revolution).
3. **Aerodynamics → rotor power** (`dmst.py`) — a Double Multiple Streamtube
   model turns the airfoil polars into the rotor's power coefficient *Cp*.
4. **Power → annual energy** (`aep.py`) — weight *Cp* by how many hours the site
   spends at each wind speed to get kWh/year.
5. **Ranking → explanation** (`explain.py`) — compute the physical reason the
   winner wins and write it as a self-contained HTML report with charts.

```
wind CSV ─▶ Weibull fit ─┐
airfoil ─▶ NeuralFoil ─▶ Viterna ─▶ DMST ─▶ Cp(λ, V) ─┼─▶ AEP ─▶ ranking ─▶ report
                                                       │
       (energy-weighted over the site's wind hours) ───┘
```

### Example result (London City, 2 m × 2 m 3-blade rotor)

`NACA 2415` leads the default 24-airfoil set. At this low-wind urban site the
blades run at low Reynolds numbers, where modest camber and thickness give the
best lift-to-drag, while famous high-lift airfoils (S1223, E423) rank **last** —
their heavy camber backfires when the blade sees reversed flow each revolution.

**Important limitation:** the DMST rotor model omits tip and strut losses, so the
absolute kWh figures are optimistic. The **ranking and the differences between
airfoils** are the trustworthy output — which is exactly what a selection tool
needs.

---

## Repository layout

```
webapp.py            Flask web app (the main way to use it)
run_ranking.py       Command-line ranking
run_report.py        Command-line explainable report
vawt_airfoil/        The pipeline package (wind, polars, dmst, aep, explain, …)
data/                London City Airport wind data (see data/README.md)
scripts/             Wind-data cleaning scripts
```

Generated outputs (`runs/`, `results/`) and the downloaded airfoil cache are
git-ignored.

---

## Status & roadmap

**Phase 1 (done):** rank existing airfoils for a site and explain the result.

**Phase 2 (planned):** invent a new airfoil — CST shape parameterization plus a
genetic algorithm that maximizes the same annual-energy objective, seeded with
the Phase 1 winners.

---

## Credits

- Airfoil geometries: [airfoiltools.com](http://airfoiltools.com) and the UIUC
  Airfoil Database (via [AeroSandbox](https://github.com/peterdsharpe/AeroSandbox)).
- Aerodynamics surrogate: [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil).
- Wind data: Meteostat (station EGLC0) and Open-Meteo — see `data/README.md`.
