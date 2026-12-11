"""Set 4 - Impact (basic method): climate, mortality and valuation."""
import numpy as np

import config as cfg


def climate(fuel_kg, nox_kg, contrail_tco2eq):
    co2 = fuel_kg * cfg.EI_CO2 / 1e3
    nox = nox_kg * cfg.GWP100_NOX / 1e3
    return dict(co2_t=co2, nox_tco2eq=nox, contrail_tco2eq=contrail_tco2eq,
                co2_nox_tco2eq=co2 + nox)


def mortality(d_o3_ppbv, d_pm_ugm3, population):
    """Tutorial 4: deaths = P * f30+ * y0 * (exp(beta*dC) - 1)."""
    pm = population * cfg.FRAC_30PLUS * cfg.BASELINE_MORT_ALLCAUSE * (np.exp(cfg.BETA_PM * d_pm_ugm3) - 1)
    o3 = population * cfg.FRAC_30PLUS * cfg.BASELINE_MORT_RESP * (np.exp(cfg.BETA_O3 * d_o3_ppbv) - 1)
    return dict(pm_deaths=float(pm.sum()), o3_deaths=float(o3.sum()),
                pm_map=pm, o3_map=o3)


def valuation(clim, deaths):
    v = dict(
        co2=clim["co2_t"] * cfg.SCC_PER_TCO2,
        nox=clim["nox_tco2eq"] * cfg.SCC_PER_TCO2,
        contrail=clim["contrail_tco2eq"] * cfg.SCC_PER_TCO2,
        ozone=deaths["o3_deaths"] * cfg.VSL,
        pm=deaths["pm_deaths"] * cfg.VSL,
    )
    v["climate_total"] = v["co2"] + v["nox"] + v["contrail"]
    v["air_quality_total"] = v["ozone"] + v["pm"]
    v["total"] = v["climate_total"] + v["air_quality_total"]
    return v
