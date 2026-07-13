"""Airfoil polars: NeuralFoil predictions extended to +/-180 deg via Viterna.

NeuralFoil is a neural-network surrogate trained on ~tens of millions of
XFOIL runs; it replaces running XFOIL directly and accepts arbitrary
shapes, which is what Phase 2 (shape optimization) needs.
"""

import numpy as np
import aerosandbox as asb
import neuralfoil as nf
from scipy.interpolate import RegularGridInterpolator

NU_AIR = 1.48e-5  # kinematic viscosity, m^2/s

# NeuralFoil is trusted in the attached/lightly-stalled range only.
ALPHA_NF = np.arange(-25.0, 25.01, 1.0)
ALPHA_FULL = np.arange(-180.0, 180.01, 1.0)


class Polar:
    """Interpolates Cl/Cd on an (alpha, log Re) grid covering +/-180 deg."""

    def __init__(self, name, alpha_deg, re_grid, cl_table, cd_table):
        self.name = name
        pts = (alpha_deg, np.log(re_grid))
        self._cl = RegularGridInterpolator(pts, cl_table, bounds_error=False, fill_value=None)
        self._cd = RegularGridInterpolator(pts, cd_table, bounds_error=False, fill_value=None)
        self.re_min, self.re_max = re_grid[0], re_grid[-1]

    def cl_cd(self, alpha_deg, re):
        alpha = np.mod(np.asarray(alpha_deg) + 180.0, 360.0) - 180.0
        re = np.clip(re, self.re_min, self.re_max)
        q = np.stack([alpha, np.log(re)], axis=-1)
        return self._cl(q), np.maximum(self._cd(q), 1e-3)


def _viterna_extend(alpha, cl, cd, cd_max=1.8):
    """Extend a +/-25 deg polar to +/-180 deg with the Viterna method."""
    cl_full = np.zeros_like(ALPHA_FULL)
    cd_full = np.zeros_like(ALPHA_FULL)

    def viterna(a_rad, cl_s, cd_s, a_s):
        # Standard Viterna coefficients anchored at the stall point (a_s, cl_s, cd_s)
        b1 = cd_max
        a1 = b1 / 2.0
        sa, ca = np.sin(a_s), np.cos(a_s)
        a2 = (cl_s - cd_max * sa * ca) * sa / ca**2
        b2 = (cd_s - cd_max * sa**2) / ca
        s, c = np.sin(a_rad), np.cos(a_rad)
        cl_v = a1 * np.sin(2 * a_rad) + a2 * c**2 / np.where(np.abs(s) < 1e-6, 1e-6, s)
        cd_v = b1 * s**2 + b2 * c
        return cl_v, cd_v

    a_hi, a_lo = np.radians(alpha[-1]), np.radians(alpha[0])
    for i, a_deg in enumerate(ALPHA_FULL):
        a = np.radians(a_deg)
        if alpha[0] <= a_deg <= alpha[-1]:
            cl_full[i] = np.interp(a_deg, alpha, cl)
            cd_full[i] = np.interp(a_deg, alpha, cd)
        elif a_deg > alpha[-1]:
            if a_deg <= 90:
                cl_full[i], cd_full[i] = viterna(a, cl[-1], cd[-1], a_hi)
            else:
                # Reflected flat-plate-like behaviour past 90 deg
                cl_v, cd_v = viterna(np.pi - a, cl[-1], cd[-1], a_hi)
                cl_full[i], cd_full[i] = -0.7 * cl_v, cd_v
        else:
            if a_deg >= -90:
                cl_v, cd_v = viterna(-a, -cl[0], cd[0], -a_lo)
                cl_full[i], cd_full[i] = -cl_v, cd_v
            else:
                cl_v, cd_v = viterna(np.pi + a, -cl[0], cd[0], -a_lo)
                cl_full[i], cd_full[i] = 0.7 * cl_v, cd_v
    return cl_full, np.maximum(cd_full, 1e-3)


def build_polar(airfoil: asb.Airfoil, re_grid, model_size="large") -> Polar:
    """Run NeuralFoil across the (alpha, Re) grid and extend to +/-180 deg."""
    cl_tab = np.zeros((len(ALPHA_FULL), len(re_grid)))
    cd_tab = np.zeros_like(cl_tab)
    for j, re in enumerate(re_grid):
        out = nf.get_aero_from_airfoil(
            airfoil=airfoil, alpha=ALPHA_NF, Re=re, model_size=model_size
        )
        cl_tab[:, j], cd_tab[:, j] = _viterna_extend(ALPHA_NF, out["CL"], out["CD"])
    return Polar(airfoil.name, ALPHA_FULL, np.asarray(re_grid, float), cl_tab, cd_tab)
