"""
Set 1 - Emissions.

Basic method   : great-circle route flown entirely at cruise, fuel burn from
                 the Breguet range equation, NOx from BFFM2, nvPM from the
                 ICAO databank evaluated at the BFFM2 reference fuel flow.
Advanced method: Poll-Schumann aircraft performance model (pycontrails, B38M)
                 + pycontrails emissions model (FFM2 NOx, MEEM2 nvPM),
                 with a Monte Carlo uncertainty estimate.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd

import config as cfg
from atmosphere import isa, speed_of_sound

G = 9.80665
R_EARTH_KM = 6371.0


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------
def great_circle(lat1, lon1, lat2, lon2, n=200):
    """n points along the great circle; returns lat, lon (deg) and distance (km)."""
    p1 = np.radians([lat1, lon1])
    p2 = np.radians([lat2, lon2])

    def xyz(lat, lon):
        return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

    a, b = xyz(*p1), xyz(*p2)
    omega = np.arccos(np.clip(np.dot(a, b), -1, 1))
    f = np.linspace(0, 1, n)[:, None]
    pts = (np.sin((1 - f) * omega) * a + np.sin(f * omega) * b) / np.sin(omega)
    lat = np.degrees(np.arcsin(pts[:, 2]))
    lon = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    return lat, lon, R_EARTH_KM * omega


def route(direction="out", n=200):
    o, d = cfg.ORIGIN, cfg.DESTINATION
    if direction == "back":
        o, d = d, o
    return great_circle(o[1], o[2], d[1], d[2], n)


# ---------------------------------------------------------------------------
# BFFM2 (Boeing Fuel Flow Method 2)
# ---------------------------------------------------------------------------
def _loglog_interp(x, xp, fp, extrapolate=True):
    """Piecewise-linear interpolation in log10-log10 space."""
    lx, lxp, lfp = np.log10(x), np.log10(xp), np.log10(fp)
    order = np.argsort(lxp)
    lxp, lfp = lxp[order], lfp[order]
    y = np.interp(lx, lxp, lfp)
    if extrapolate:
        lo, hi = lx < lxp[0], lx > lxp[-1]
        y = np.where(lo, lfp[0] + (lx - lxp[0]) * (lfp[1] - lfp[0]) / (lxp[1] - lxp[0]), y)
        y = np.where(hi, lfp[-1] + (lx - lxp[-1]) * (lfp[-1] - lfp[-2]) / (lxp[-1] - lxp[-2]), y)
    return 10 ** y


def bffm2(ff_engine_kg_s, t_k, p_pa, mach):
    """
    Cruise emission indices from BFFM2.

    Returns EI NOx (g/kg), EI nvPM mass (mg/kg), EI nvPM number (#/kg).
    """
    theta, delta = t_k / 288.15, p_pa / 101_325.0
    ff_icao = np.array(cfg.ICAO_FUEL_FLOW_KG_S) * np.array(cfg.BFFM2_INSTALL_CORR)

    # 1. Convert the in-flight fuel flow to its sea-level-static equivalent
    ff_ref = ff_engine_kg_s / delta * theta ** 3.8 * np.exp(0.2 * mach ** 2)

    # 2. Reference EI from the ICAO log-log curve
    ei_nox_ref = _loglog_interp(ff_ref, ff_icao, cfg.ICAO_EI_NOX_G_KG)

    # 3. Correct back to altitude, including humidity
    h = -19.0 * (cfg.CRUISE_SPECIFIC_HUMIDITY - 0.0063)
    ei_nox = ei_nox_ref * np.exp(h) * np.sqrt(delta ** 1.02 / theta ** 3.3)

    # nvPM: ICAO values at the same reference fuel flow (no altitude correction
    # in the basic method). Values are held constant outside the ICAO range.
    if cfg.NVPM_INTERP == "loglog":
        ei_nvpm_m = _loglog_interp(ff_ref, ff_icao, cfg.ICAO_EI_NVPM_MASS_MG_KG, extrapolate=False)
        ei_nvpm_n = _loglog_interp(ff_ref, ff_icao, cfg.ICAO_EI_NVPM_NUM_PER_KG, extrapolate=False)
    else:
        order = np.argsort(ff_icao)
        ei_nvpm_m = np.interp(ff_ref, ff_icao[order], np.array(cfg.ICAO_EI_NVPM_MASS_MG_KG)[order])
        ei_nvpm_n = np.interp(ff_ref, ff_icao[order], np.array(cfg.ICAO_EI_NVPM_NUM_PER_KG)[order])
    return ei_nox, ei_nvpm_m, ei_nvpm_n



# Basic method
# ---------------------------------------------------------------------------
def cruise_mission(direction="out"):
    """Tutorial 1 'cruise_mission': distance (km), cruise speed (m/s), time (s)."""
    lat, lon, dist_km = route(direction)
    v = cfg.CRUISE_MACH * speed_of_sound(cfg.CRUISE_TEMP_K)   # V = M * sqrt(gamma R T)
    return lat, lon, dist_km, v, dist_km * 1000 / v


def cruise_fuel(l_over_d, distance_m, mass_end_kg):
    """
    Tutorial 1 'cruise_fuel': Breguet range equation
        m_fuel = m_end * (exp(c * d) - 1),   c = g / (L/D * LHV * eta_overall)
    """
    c = G / (l_over_d * cfg.FUEL_LHV_J_KG * cfg.ETA_OVERALL)
    return mass_end_kg * (np.exp(c * distance_m) - 1)


def basic_flight(direction="out"):
    """One cruise-only flight: Breguet fuel burn + BFFM2 at the mean cruise fuel flow."""
    lat, lon, dist_km, v, t_s = cruise_mission(direction)
    t_k = cfg.CRUISE_TEMP_K
    _, p_pa = isa(cfg.CRUISE_ALT_M)

    payload = cfg.LOAD_FACTOR * cfg.N_SEATS * cfg.MASS_PER_PAX_KG
    m_end = cfg.OEW_KG + payload + cfg.RESERVE_FUEL_KG
    fuel_total = cruise_fuel(cfg.LIFT_TO_DRAG, dist_km * 1000, m_end)

    # Mean fuel flow per engine -> BFFM2 emission indices (Tutorial 1)
    ff_eng = fuel_total / t_s / cfg.N_ENGINES
    ei_nox, ei_m, ei_n = bffm2(ff_eng, t_k, p_pa, cfg.CRUISE_MACH)

    # Spread the fuel evenly along the route for gridding
    n_seg = lat.size - 1
    fuel = np.full(n_seg, fuel_total / n_seg)
    return _segments(lat, lon, np.full(lat.size, cfg.CRUISE_ALT_M), fuel, ei_nox, ei_m, ei_n,
                     dist_km=dist_km, takeoff_mass=m_end + fuel_total,
                     cruise_time_s=t_s, ff_engine_kg_s=ff_eng, cruise_speed_m_s=v)


def _segments(lat, lon, alt, fuel, ei_nox_g, ei_nvpm_m_mg, ei_nvpm_n, **extra):
    mid = lambda a: 0.5 * (a[:-1] + a[1:])
    seg = dict(lat=mid(lat), lon=_mid_lon(lon), alt=mid(alt), fuel_kg=fuel,
               nox_kg=fuel * ei_nox_g / 1e3,
               nvpm_mass_kg=fuel * ei_nvpm_m_mg / 1e6,
               nvpm_num=fuel * ei_nvpm_n)
    seg.update(extra)
    return seg


def _mid_lon(lon):
    d = (lon[1:] - lon[:-1] + 180) % 360 - 180
    return (lon[:-1] + d / 2 + 180) % 360 - 180

def p3t3_ratio():
    """EI NOx ratio P3-T3 (pyCycle) / FFM2, saved by pycycle_nox.py."""
    if not os.path.exists(cfg.PYCYCLE_RESULT_FILE):
        raise FileNotFoundError(f"{cfg.PYCYCLE_RESULT_FILE} not found: run 'python pycycle_nox.py' first, "
                                f"or set ADVANCED_NOX_METHOD = 'ffm2' in config.py")
    with open(cfg.PYCYCLE_RESULT_FILE) as fh:
        return json.load(fh)["ratio_p3t3_to_ffm2"]


# Advanced method (pycontrails)
# ---------------------------------------------------------------------------
def advanced_flight(direction="out", alt_m=None, mach=None, nvpm_method=None, nox_method=None):
    """
    One cruise-only flight with the Poll-Schumann model + pycontrails emissions.

    Fuel burn: Poll-Schumann (B38M). NOx: FFM2 on the PS fuel flow.
    nvPM: "meem" = MEEM2 (Ahrens et al. 2025) or "t4t2" = T4/T2 (Teoh et al.).
    """
    from pycontrails import Flight
    from pycontrails.models.emissions import Emissions
    from pycontrails.models.ps_model import PSFlight

    alt_m = cfg.CRUISE_ALT_M if alt_m is None else alt_m
    mach = cfg.CRUISE_MACH if mach is None else mach
    nvpm_method = cfg.ADVANCED_NVPM_METHOD if nvpm_method is None else nvpm_method
    nox_method = cfg.ADVANCED_NOX_METHOD if nox_method is None else nox_method
    lat, lon, dist_km = route(direction)
    n = lat.size
    t_k, p_pa = isa(alt_m)
    tas = mach * speed_of_sound(t_k)
    seg_time_s = dist_km * 1000 / (n - 1) / tas
    time = pd.Timestamp("2019-01-01 09:00") + pd.to_timedelta(np.arange(n) * seg_time_s, unit="s")

    fl = Flight(longitude=lon, latitude=lat, altitude=np.full(n, alt_m), time=time,
                aircraft_type="B38M", flight_id=direction)
    fl["air_temperature"] = np.full(n, float(t_k))
    fl["specific_humidity"] = np.full(n, max(cfg.CRUISE_SPECIFIC_HUMIDITY, 1e-6))
    fl["true_airspeed"] = np.full(n, float(tas))
    fl["u_wind"] = np.zeros(n)
    fl["v_wind"] = np.zeros(n)
    fl.attrs["passenger_load_factor"] = cfg.LOAD_FACTOR
    fl.attrs["cargo_load_factor"] = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fl = PSFlight().eval(fl)
        fl = Emissions(params={"use_meem": nvpm_method == "meem"}).eval(fl)

        fuel = np.asarray(fl["fuel_burn"])[:-1]
    take = lambda k: np.asarray(fl[k])[:-1]
    ei_nox = take("nox_ei") * 1e3                      # FFM2 (g/kg)
    if nox_method == "p3t3":
        ei_nox = ei_nox * p3t3_ratio()                 # pyCycle + P3-T3
    return _segments(lat, lon, np.full(n, alt_m), fuel,
                     ei_nox, take("nvpm_ei_m") * 1e6, take("nvpm_ei_n"),
                        dist_km=dist_km, takeoff_mass=float(fl["aircraft_mass"][0]),
                          nvpm_source=fl.attrs.get("nvpm_data_source", "?"))


def advanced_monte_carlo(n_samples=None, seed=0):
    """
    Annual totals (fuel, NOx, nvPM number) for random cruise altitudes, Mach
    numbers and emission-index errors. Returns a dict of sample arrays.
    """
    n_samples = n_samples or cfg.MC_SAMPLES
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_samples) for k in ("fuel_kg", "nox_kg", "nvpm_num", "nvpm_mass_kg")}
    for i in range(n_samples):
        alt = rng.uniform(*cfg.MC_ALT_RANGE_M)
        mach = rng.uniform(*cfg.MC_MACH_RANGE)
        f_nox = rng.lognormal(0, cfg.MC_EI_NOX_REL_SD)
        f_pm = rng.lognormal(0, cfg.MC_EI_NVPM_REL_SD)
        tot = annual_totals([advanced_flight("out", alt, mach), advanced_flight("back", alt, mach)])
        out["fuel_kg"][i] = tot["fuel_kg"]
        out["nox_kg"][i] = tot["nox_kg"] * f_nox
        out["nvpm_num"][i] = tot["nvpm_num"] * f_pm
        out["nvpm_mass_kg"][i] = tot["nvpm_mass_kg"] * f_pm
    return out



# Totals and gridding
# ---------------------------------------------------------------------------
def annual_totals(flights):
    """flights = [outbound, return] segment dicts; scaled to one year."""
    days = cfg.FLIGHTS_PER_YEAR / len(flights)
    keys = ("fuel_kg", "nox_kg", "nvpm_mass_kg", "nvpm_num")
    tot = {k: days * sum(f[k].sum() for f in flights) for k in keys}
    tot.update(fuel_species(tot["fuel_kg"]))
    return tot


def fuel_species(fuel_kg, fsc=None):
    """Tutorial 1: CO2, H2O, SO2 and SO4 scale directly with fuel burned."""
    fsc = cfg.FUEL_SULPHUR_CONTENT if fsc is None else fsc
    return dict(co2_kg=cfg.EI_CO2 * fuel_kg,
                h2o_kg=cfg.EI_H2O * fuel_kg,
                so2_kg=cfg.SULPHUR_TO_SO2 * fsc * fuel_kg * 64 / 32,
                so4_kg=cfg.SULPHUR_TO_SO4 * fsc * fuel_kg * 96 / 32)


def grid_fuel(flights, dz=100.0, z_top=15_000.0):
    """
    Annual fuel burn on a 1deg x 1deg x 100 m grid.
    Returns (fuel[alt, lat, lon] in kg, lat_edges, lon_edges, alt_edges).
    """
    days = cfg.FLIGHTS_PER_YEAR / len(flights)
    lat_e = np.arange(-90, 91, 1.0)
    lon_e = np.arange(-180, 181, 1.0)
    z_e = np.arange(0, z_top + dz, dz)
    grid = np.zeros((z_e.size - 1, lat_e.size - 1, lon_e.size - 1))
    for f in flights:
        i_z = np.clip(np.digitize(f["alt"], z_e) - 1, 0, z_e.size - 2)
        i_y = np.clip(np.digitize(f["lat"], lat_e) - 1, 0, lat_e.size - 2)
        i_x = np.clip(np.digitize(f["lon"], lon_e) - 1, 0, lon_e.size - 2)
        np.add.at(grid, (i_z, i_y, i_x), f["fuel_kg"] * days)
    return grid, lat_e, lon_e, z_e


def cell_area_km2(lat_e, lon_e):
    """Area of each 1deg cell, shape [lat, lon]."""
    dlon = np.radians(np.diff(lon_e))
    band = np.diff(np.sin(np.radians(lat_e)))
    return R_EARTH_KM ** 2 * np.outer(band, dlon)
