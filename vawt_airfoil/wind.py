"""Wind resource model: Weibull fit of observed hourly wind speeds.

Speeds are measured at 10 m (airport anemometer height). Use `shear`
to extrapolate to hub height with a power law.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


MEASUREMENT_HEIGHT_M = 10.0


@dataclass
class WindResource:
    weibull_k: float          # shape
    weibull_c: float          # scale, m/s
    mean_speed: float         # m/s at hub height
    hub_height: float         # m
    n_hours: int              # hours of data behind the fit

    def pdf(self, v):
        """Weibull probability density at wind speed v (m/s)."""
        return stats.weibull_min.pdf(v, self.weibull_k, scale=self.weibull_c)

    def hours_per_year(self, v_bins):
        """Hours/year in each wind-speed bin. v_bins: 1D array of bin edges."""
        cdf = stats.weibull_min.cdf(v_bins, self.weibull_k, scale=self.weibull_c)
        return 8760.0 * np.diff(cdf)


def load_wind_resource(
    csv_path,
    hub_height_m: float = 10.0,
    shear_exponent: float = 0.14,
) -> WindResource:
    """Fit a Weibull distribution to an hourly observed wind CSV.

    Expects a `wind_speed_m_s` column (the EGLC0 observed files have it).
    """
    df = pd.read_csv(csv_path)
    v = df["wind_speed_m_s"].dropna().to_numpy()
    v = v * (hub_height_m / MEASUREMENT_HEIGHT_M) ** shear_exponent

    # Weibull can't handle exact zeros (calm hours); nudge them slightly.
    v = np.clip(v, 0.01, None)
    k, _, c = stats.weibull_min.fit(v, floc=0)

    return WindResource(
        weibull_k=k,
        weibull_c=c,
        mean_speed=float(v.mean()),
        hub_height=hub_height_m,
        n_hours=len(v),
    )
