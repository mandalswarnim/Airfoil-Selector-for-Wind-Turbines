"""Annual energy production: Weibull-weighted power over the wind year."""

import numpy as np

from .dmst import RHO_AIR, Rotor, cp_curve
from .polars import Polar
from .wind import WindResource

V_CUT_IN = 2.0    # m/s: below this a small VAWT won't self-sustain
V_CUT_OUT = 20.0  # m/s


def evaluate_airfoil(polar: Polar, rotor: Rotor, wind: WindResource,
                     v_bins=None, assume_mppt=True):
    """AEP (kWh/yr, aerodynamic) for one airfoil at this site.

    assume_mppt=True: controller tracks the optimal TSR at every wind speed.
    Otherwise the TSR that is optimal at the site's mean speed is held fixed
    (fixed-speed operation would need a different treatment; this is the
    variable-speed, fixed-TSR approximation).
    """
    if v_bins is None:
        v_bins = np.arange(V_CUT_IN, 14.5, 0.5)
    v_mid = 0.5 * (v_bins[:-1] + v_bins[1:])
    hours = wind.hours_per_year(v_bins)

    if assume_mppt:
        cp_best = np.zeros_like(v_mid)
        tsr_best = np.zeros_like(v_mid)
        for i, v in enumerate(v_mid):
            tsr, cp = cp_curve(v, rotor, polar)
            j = int(np.argmax(cp))
            cp_best[i], tsr_best[i] = max(cp[j], 0.0), tsr[j]
    else:
        tsr, cp0 = cp_curve(wind.mean_speed, rotor, polar)
        j = int(np.argmax(cp0))
        tsr_best = np.full_like(v_mid, tsr[j])
        cp_best = np.array([
            max(0.0, cp_curve(v, rotor, polar, tsr_grid=[tsr[j]])[1][0])
            for v in v_mid
        ])

    power_w = cp_best * 0.5 * RHO_AIR * rotor.swept_area * v_mid**3
    power_w[v_mid > V_CUT_OUT] = 0.0
    aep_kwh = float(np.sum(power_w * hours) / 1000.0)

    return {
        "airfoil": polar.name,
        "aep_kwh": aep_kwh,
        "v_mid": v_mid,
        "hours": hours,
        "cp": cp_best,
        "tsr": tsr_best,
        "cp_at_mean": float(np.interp(wind.mean_speed, v_mid, cp_best)),
        "cp_max": float(cp_best.max()),
    }
