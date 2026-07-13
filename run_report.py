"""Generate the explainable HTML report from an existing ranking.

Usage:  .venv/bin/python run_report.py [--top 3] [--reference naca0018]
Reads results/airfoil_ranking.csv (produced by run_ranking.py), re-evaluates
the top airfoils plus a reference section, and writes results/report.html.
"""

import argparse
import pathlib

import pandas as pd

from run_ranking import RE_GRID, WIND_CSV
from vawt_airfoil.aep import evaluate_airfoil
from vawt_airfoil.airfoils import get_airfoil
from vawt_airfoil.dmst import Rotor
from vawt_airfoil.explain import write_report
from vawt_airfoil.polars import build_polar
from vawt_airfoil.wind import load_wind_resource


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--reference", default="naca0018",
                    help="baseline airfoil the narrative compares against")
    args = ap.parse_args()

    out = pathlib.Path("results")
    df = pd.read_csv(out / "airfoil_ranking.csv", index_col="rank")

    wind = load_wind_resource(WIND_CSV)
    rotor = Rotor()

    specs = df.head(args.top)["airfoil"].tolist()
    if args.reference not in specs:
        specs.append(args.reference)
    else:
        # reference must sit last for the narrative; move it there
        specs = [s for s in specs if s != args.reference] + [args.reference]

    airfoils, polars, results = [], [], []
    for spec in specs:
        print(f"evaluating {spec} ...")
        af = get_airfoil(spec)
        polar = build_polar(af, RE_GRID)
        airfoils.append(af)
        polars.append(polar)
        results.append(evaluate_airfoil(polar, rotor, wind))

    report = out / "report.html"
    write_report(report, wind, rotor, df, airfoils, polars, results)
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
