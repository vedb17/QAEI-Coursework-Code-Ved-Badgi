"""
Set 3 - Contrails (basic method).

QAEI_Contrails/<NAME>_MM.npz hold one pycontrails contrail energy forcing
(ef, in J) per day for 2019, for a 09:00 UTC departure. The return flight is
assumed to have the same forcing as the outbound one.
"""
import os

import numpy as np

import config as cfg


def load_ef(data_dir):
    """Daily per-flight energy forcing for the whole year (J) and route distance (km)."""
    ef, dist = [], None
    for month in range(1, 13):
        f = np.load(os.path.join(data_dir, "QAEI_Contrails", f"{cfg.DATA_NAME}_{month:02d}.npz"),
                    allow_pickle=True)
        ef.append(np.asarray(f["ef"], dtype=float))
        dist = float(f["distance_in_km"])
    return np.nan_to_num(np.concatenate(ef)), dist


def ef_to_tco2eq(ef_joules):
    """
    Convert energy forcing (J) to tonnes CO2-equivalent over 100 years.
    1 kg CO2 delivers AGWP100 * A_earth * seconds_per_year joules.
    """
    j_per_kg_co2 = cfg.AGWP100_CO2 * cfg.EARTH_AREA_M2 * cfg.SECONDS_PER_YEAR
    return ef_joules * cfg.CONTRAIL_EFFICACY / j_per_kg_co2 / 1e3


def contrail_summary(data_dir, ef_factor=1.0):
    ef, dist = load_ef(data_dir)
    ef = ef * ef_factor
    flights_per_day = cfg.FLIGHTS_PER_YEAR / ef.size        # = 2 (out and back)
    ef_year = ef.sum() * flights_per_day
    return dict(
        ef_annual_J=ef_year,
        tco2eq=ef_to_tco2eq(ef_year),
        pct_warming=100 * np.mean(ef > 0),
        pct_cooling=100 * np.mean(ef < 0),
        pct_none=100 * np.mean(ef == 0),
        ef_per_km_J=ef.mean() / dist,
        distance_km=dist,
    )
