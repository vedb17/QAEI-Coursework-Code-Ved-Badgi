"""
Set 2 - Composition (basic method), following Tutorial 2.

The GEOS-Chem runs in GC_Output assume 28.1 Gg NOx per year on the route.
The airline's effect is (route run - baseline) scaled by our NOx / 28.1 Gg
(Tutorial 2 "linear assumption").
"""
import os

import numpy as np
import xarray as xr

import config as cfg

MW_AIR = 28.97e-3      # kg/mol
MW_O3 = 48.0e-3        # kg/mol
MOL_M2_PER_DU = 4.4615e-4   # Tutorial 2: 1 DU = 4.4615e-4 mol/m2


def load_gc(data_dir):
    gc = os.path.join(data_dir, "GC_Output")
    case = np.load(os.path.join(gc, f"{cfg.DATA_NAME.lower()}_data_v2.npz"))
    base = np.load(os.path.join(gc, "base_data_v2.npz"))
    grid = xr.open_dataset(os.path.join(gc, "c48_grid.nc4"))
    return case, base, grid


def o3_is_mixing_ratio(d):
    """True if mean_global_O3 is a mixing ratio (mol/mol), False if it is a mass (kg)."""
    return float(np.nanmax(d["mean_global_O3"])) < 1e-3


def o3_moles(d):
    """Moles of O3 in every grid cell, [72,6,48,48] (Tutorial 2 calc_burden)."""
    if o3_is_mixing_ratio(d):
        return d["mean_global_O3"] * d["mean_global_air_mass"] / MW_AIR   # vv x moles of air
    return d["mean_global_O3"] / MW_O3                                    # kg -> mol


def surface_o3_ppbv(d):
    x = d["mean_sfc_O3"]
    return x * 1e9 if float(np.nanmax(x)) < 1e-3 else x   # mol/mol -> ppbv, or already ppbv


def calc_exposure(conc, population):
    """Tutorial 2: population-weighted mean exposure = sum(P*dC) / sum(P)."""
    return float((conc * population).sum() / population.sum())


def composition_response(data_dir, nox_kg_per_year):
    """
    Returns a dict with:
      d_sfc_o3_ppbv  [6,48,48]  change in surface ozone (ppbv)
      d_sfc_pm_ugm3  [6,48,48]  change in surface PM2.5 (ug m-3)
      d_column_du    [6,48,48]  change in column ozone (DU)
      d_column_du_mean          area-weighted global mean column change (DU)
      d_global_o3_tg            change in total global ozone mass (Tg)
      scale                     NOx scaling factor applied
    """
    case, base, _ = load_gc(data_dir)
    scale = nox_kg_per_year / cfg.GC_REFERENCE_NOX_KG

    d_o3 = (surface_o3_ppbv(case) - surface_o3_ppbv(base)) * scale
    d_pm = (case["mean_sfc_PM"] - base["mean_sfc_PM"]) * scale            # ug m-3

    d_mol = (o3_moles(case) - o3_moles(base)) * scale                     # [72,6,48,48]
    d_glob_tg = float(d_mol.sum() * MW_O3 / 1e9)                          # kg -> Tg
    area = case["cs_area"]                                                # m2
    d_col = d_mol.sum(axis=0) / area / MOL_M2_PER_DU                      # DU
    d_col_mean = float((d_col * area).sum() / area.sum())

    return dict(d_sfc_o3_ppbv=d_o3, d_sfc_pm_ugm3=d_pm,
                d_column_du=d_col, d_column_du_mean=d_col_mean,
                d_global_o3_tg=d_glob_tg, scale=scale)


def load_population(data_dir):
    """Population (number of people per grid cell) on the C48 grid, shape [6,48,48]."""
    path = os.path.join(data_dir, "GC_Output", "Population_2015_c48.nc")
    ds = xr.open_dataset(path)
    if "pop" in ds:
        arr = ds["pop"].values
    else:   # fall back to density x cell area
        case, _, _ = load_gc(data_dir)
        arr = ds["pop_per_m2"].values * case["cs_area"]
    return np.nan_to_num(np.asarray(arr, dtype=float).reshape(-1, 6, 48, 48)[0])
