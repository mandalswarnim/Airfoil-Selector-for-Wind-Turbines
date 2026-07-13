"""Double Multiple Streamtube (DMST) model for an H-rotor Darrieus VAWT.

Paraschivoiu-style: the rotor is split into an upwind and a downwind
half; each streamtube's axial induction is solved by matching blade-element
force against momentum theory. Downwind streamtubes see the decelerated
equilibrium wake velocity of their paired upwind streamtube.
"""

from dataclasses import dataclass

import numpy as np

from .polars import NU_AIR, Polar

RHO_AIR = 1.225  # kg/m^3


@dataclass
class Rotor:
    radius: float = 1.0        # m
    height: float = 2.0        # m (blade span)
    n_blades: int = 3
    chord: float = 0.1         # m
    pitch_deg: float = 0.0     # fixed blade pitch offset

    @property
    def swept_area(self):
        return 2.0 * self.radius * self.height

    @property
    def solidity(self):
        return self.n_blades * self.chord / self.radius


def _solve_induction(theta, v_in, tsr_abs, rotor: Rotor, polar: Polar, v_inf):
    """Solve axial induction for one streamtube. Returns (a, W, Ct)."""
    a = 0.1
    w = v_in
    ct_tan = 0.0
    sin_t = np.sin(theta)
    for _ in range(60):
        v = v_in * (1.0 - a)
        vn = v * sin_t
        vt = tsr_abs * v_inf + v * np.cos(theta)
        w = np.hypot(vn, vt)
        alpha = np.degrees(np.arctan2(vn, vt)) + rotor.pitch_deg
        re = w * rotor.chord / NU_AIR
        cl, cd = polar.cl_cd(alpha, re)
        cl, cd = np.asarray(cl).item(), np.asarray(cd).item()
        a_rad = np.radians(alpha)
        cn = cl * np.cos(a_rad) + cd * np.sin(a_rad)
        ct_tan = cl * np.sin(a_rad) - cd * np.cos(a_rad)
        # Streamwise blade force vs momentum through this tube
        thrust = (
            rotor.n_blades * rotor.chord * w**2
            * (cn * sin_t - ct_tan * np.cos(theta))
            / (2.0 * np.pi * rotor.radius * abs(sin_t) * v_in**2)
        )
        thrust = np.clip(thrust, 0.0, 1.6)
        if thrust < 0.96:
            a_new = 0.5 * (1.0 - np.sqrt(1.0 - thrust))
        else:  # Glauert empirical branch for heavily loaded tubes
            a_new = 0.143 + np.sqrt(0.0203 - 0.6427 * (0.889 - thrust))
        a_next = 0.7 * a + 0.3 * np.clip(a_new, 0.0, 0.95)
        if abs(a_next - a) < 1e-5:
            a = a_next
            break
        a = a_next
    return a, w, float(ct_tan)


def power_coefficient(tsr, v_inf, rotor: Rotor, polar: Polar, n_tubes=36):
    """Rotor Cp at tip-speed ratio `tsr` and free-stream speed `v_inf` (m/s)."""
    d_theta = np.pi / n_tubes
    # Streamtube centres, avoiding sin(theta)=0 singularities at 0 and pi
    thetas_up = np.linspace(d_theta / 2, np.pi - d_theta / 2, n_tubes)

    torque = 0.0
    for th in thetas_up:
        # Upwind pass
        a_up, w_up, ct_up = _solve_induction(th, v_inf, tsr, rotor, polar, v_inf)
        # Paired downwind tube (same lateral offset), fed by the upwind wake
        v_e = v_inf * max(1.0 - 2.0 * a_up, 0.05)
        _, w_dn, ct_dn = _solve_induction(2.0 * np.pi - th, v_e, tsr, rotor, polar, v_inf)

        for w, ct in ((w_up, ct_up), (w_dn, ct_dn)):
            torque += (
                rotor.n_blades / (2.0 * np.pi)
                * 0.5 * RHO_AIR * w**2 * rotor.chord * rotor.height
                * ct * rotor.radius * d_theta
            )

    omega = tsr * v_inf / rotor.radius
    p_wind = 0.5 * RHO_AIR * rotor.swept_area * v_inf**3
    return torque * omega / p_wind


def cp_curve(v_inf, rotor: Rotor, polar: Polar, tsr_grid=None):
    """Cp over a TSR sweep at one wind speed. Returns (tsr_grid, cp_array)."""
    if tsr_grid is None:
        tsr_grid = np.arange(1.0, 6.01, 0.25)
    cp = np.array([power_coefficient(t, v_inf, rotor, polar) for t in tsr_grid])
    return np.asarray(tsr_grid), cp
