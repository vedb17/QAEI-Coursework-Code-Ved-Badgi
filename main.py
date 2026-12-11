"""
QAEI coursework - airline impact assessment beyond CO2.
Budget airline: Boeing 737 MAX 8, Stansted <-> Berlin.

Usage:
    python3 main.py path/to/data [--mc-samples N]

path/to/data must contain Emissions/, GC_Output/ and QAEI_Contrails/.
Writes Results_Basic/ and Results_Advanced/ in the current directory.
"""
import argparse
import os

import numpy as np

import config as cfg
import composition
import contrails
import emissions
import impact
import plotting


def assess(data_dir, flights, saf=False):
    """Run Sets 2-4 for a pair of flights (outbound, return). Returns all results."""
    tot = emissions.annual_totals(flights)
    if saf:
        tot["nox_kg"] *= cfg.SAF_NOX_FACTOR
        tot["nvpm_num"] *= cfg.SAF_NVPM_FACTOR
        tot["nvpm_mass_kg"] *= cfg.SAF_NVPM_FACTOR
        tot.update(emissions.fuel_species(tot["fuel_kg"], fsc=0.0))   # sulphur-free

    comp = composition.composition_response(data_dir, tot["nox_kg"])
    con = contrails.contrail_summary(data_dir, cfg.SAF_CONTRAIL_EF_FACTOR if saf else 1.0)
    pop = composition.load_population(data_dir)
    comp["pw_o3_pptv"] = composition.calc_exposure(comp["d_sfc_o3_ppbv"] * 1e3, pop)
    comp["pw_pm_ngm3"] = composition.calc_exposure(comp["d_sfc_pm_ugm3"] * 1e3, pop)
    deaths = impact.mortality(comp["d_sfc_o3_ppbv"], comp["d_sfc_pm_ugm3"], pop)
    clim = impact.climate(tot["fuel_kg"], tot["nox_kg"], con["tco2eq"])
    money = impact.valuation(clim, deaths)
    fuel_cost = tot["fuel_kg"] * cfg.JET_FUEL_PRICE_PER_KG * (cfg.SAF_FUEL_PRICE_FACTOR if saf else 1.0)
    return dict(tot=tot, comp=comp, con=con, deaths=deaths, clim=clim, money=money,
                fuel_cost=fuel_cost)


def write_numerical(r, path, title, extra_lines=()):
    t, c, k, d, cl, m = r["tot"], r["comp"], r["con"], r["deaths"], r["clim"], r["money"]
    cur = cfg.CURRENCY
    lines = [
        f"# {title}",
        f"# Budget airline: B737 MAX 8, Stansted-Berlin, {cfg.FLIGHTS_PER_YEAR} flights/yr, cruise only",
        "",
        "## Annual emissions",
        f"Fuel burn (kg fuel)                      = {t['fuel_kg']:.4e}",
        f"CO2 emissions (kg CO2)                   = {t['fuel_kg'] * cfg.EI_CO2:.4e}",
        f"NOx emissions (kg NOx, NO2 basis)        = {t['nox_kg']:.4e}",
        f"nvPM emissions (number of particles)     = {t['nvpm_num']:.4e}",
        f"nvPM emissions (kg)                      = {t['nvpm_mass_kg']:.4e}",
        f"H2O emissions (kg)                       = {t['h2o_kg']:.4e}",
        f"SO2 emissions (kg)                       = {t['so2_kg']:.4e}",
        f"SO4 emissions (kg)                       = {t['so4_kg']:.4e}",
        "",
        "## Composition",
        f"Total change in global ozone (Tg)        = {c['d_global_o3_tg']:.4e}",
        f"NOx scaling factor vs 28.1 Gg (-)        = {c['scale']:.4e}",
        f"Change in column ozone (mDU, global mean) = {c['d_column_du_mean'] * 1e3:.4e}",
        f"Pop-weighted surface ozone change (pptv) = {c['pw_o3_pptv']:.4e}",
        f"Pop-weighted surface PM2.5 change (ng/m3) = {c['pw_pm_ngm3']:.4e}",
        "",
        "## Mortality (deaths per year, worldwide)",
        f"Ozone mortalities                        = {d['o3_deaths']:.4f}",
        f"PM2.5 mortalities                        = {d['pm_deaths']:.4f}",
        "",
        "## Climate (tCO2-eq, GWP100)",
        f"CO2 (tCO2)                               = {cl['co2_t']:.4e}",
        f"NOx (tCO2 eq)                            = {cl['nox_tco2eq']:.4e}",
        f"CO2 + NOx (tCO2 eq)                      = {cl['co2_nox_tco2eq']:.4e}",
        f"Contrails (tCO2 eq)                      = {cl['contrail_tco2eq']:.4e}",
        "",
        "## Contrails",
        f"Flights with net cooling contrail (%)    = {k['pct_cooling']:.2f}",
        f"Flights with net warming contrail (%)    = {k['pct_warming']:.2f}",
        f"Flights with no contrail forcing (%)     = {k['pct_none']:.2f}",
        f"Annual contrail energy forcing (J)       = {k['ef_annual_J']:.4e}",
        f"Mean net energy forcing per flight (J)   = {k['ef_annual_J'] / cfg.FLIGHTS_PER_YEAR:.4e}",
        f"Mean net energy forcing per km (J/km)    = {k['ef_per_km_J']:.4e}",
        "",
        f"## Monetised impacts ({cur} per year)",
        f"Climate - CO2                            = {m['co2']:.4e}",
        f"Climate - NOx                            = {m['nox']:.4e}",
        f"Climate - contrails                      = {m['contrail']:.4e}",
        f"Climate - total                          = {m['climate_total']:.4e}",
        f"Air quality - ozone                      = {m['ozone']:.4e}",
        f"Air quality - PM2.5                      = {m['pm']:.4e}",
        f"Air quality - total                      = {m['air_quality_total']:.4e}",
        f"TOTAL environmental cost                 = {m['total']:.4e}",
        f"Cost per available seat-km ({cur}/ASK)  = {m['total'] / (cfg.N_SEATS * k['distance_km'] * cfg.FLIGHTS_PER_YEAR):.4e}",
        "",
        f"Fuel cost ({cur})                          = {r['fuel_cost']:.4e}",
    ]
    lines += list(extra_lines)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def write_saf_comparison(bau, saf, path):
    db = bau["money"]["total"] - saf["money"]["total"]
    dc = saf["fuel_cost"] - bau["fuel_cost"]
    cur = cfg.CURRENCY
    lines = [
        "# BAU vs SAF comparison (per year)",
        f"# SAF assumptions: NOx x{cfg.SAF_NOX_FACTOR}, nvPM x{cfg.SAF_NVPM_FACTOR}, "
        f"contrail EF x{cfg.SAF_CONTRAIL_EF_FACTOR}, fuel price x{cfg.SAF_FUEL_PRICE_FACTOR}",
        f"{'':28s}{'BAU':>14s}{'SAF':>14s}",
    ]
    for k in ("co2", "nox", "contrail", "ozone", "pm", "total"):
        lines.append(f"Damage {k:21s}{bau['money'][k]:14.4e}{saf['money'][k]:14.4e}")
    lines.append(f"{'Fuel cost':28s}{bau['fuel_cost']:14.4e}{saf['fuel_cost']:14.4e}")
    lines += [
        "",
        f"Avoided environmental damage ({cur})   = {db:.4e}",
        f"Extra fuel cost ({cur})                = {dc:.4e}",
        f"Net benefit of SAF ({cur})             = {db - dc:.4e}",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def make_maps(data_dir, flights, r, out_dir):
    fuel3d, lat_e, lon_e, _ = emissions.grid_fuel(flights)
    fuel2d = fuel3d.sum(axis=0) / emissions.cell_area_km2(lat_e, lon_e)
    plotting.plot_fuel(fuel2d, lat_e, lon_e, os.path.join(out_dir, "Fuelburn.png"))
    np.save(os.path.join(out_dir, "fuel_grid_1x1x100m.npy"), fuel3d.astype(np.float32))

    _, _, grid = composition.load_gc(data_dir)
    plotting.plot_cubed_sphere(grid, r["comp"]["d_sfc_o3_ppbv"] * 1e3,
                               "Change in surface ozone (pptv)", os.path.join(out_dir, "Ozone.png"),
                               "Annual-mean surface ozone change")
    plotting.plot_cubed_sphere(grid, r["comp"]["d_sfc_pm_ugm3"] * 1e3,
                               "Change in surface PM$_{2.5}$ (ng m$^{-3}$)",
                               os.path.join(out_dir, "PM.png"), "Annual-mean surface PM2.5 change")


def monte_carlo_lines(data_dir, n):
    """Propagate advanced-method uncertainty through to total cost."""
    print(f"  Monte Carlo uncertainty ({n} samples)...")
    s = emissions.advanced_monte_carlo(n)
    pop = composition.load_population(data_dir)
    con = contrails.contrail_summary(data_dir)
    deaths_tot, cost = np.empty(n), np.empty(n)
    for i in range(n):
        comp = composition.composition_response(data_dir, s["nox_kg"][i])
        d = impact.mortality(comp["d_sfc_o3_ppbv"], comp["d_sfc_pm_ugm3"], pop)
        m = impact.valuation(impact.climate(s["fuel_kg"][i], s["nox_kg"][i], con["tco2eq"]), d)
        deaths_tot[i], cost[i] = d["o3_deaths"] + d["pm_deaths"], m["total"]

    def row(name, x):
        p5, p50, p95 = np.percentile(x, [5, 50, 95])
        return f"{name:38s} {p5:12.4e} {p50:12.4e} {p95:12.4e}"

    return ["", f"## Advanced-method uncertainty (Monte Carlo, n={n})",
            f"# Cruise altitude {cfg.MC_ALT_RANGE_M} m, Mach {cfg.MC_MACH_RANGE}, "
            f"EI NOx sd {cfg.MC_EI_NOX_REL_SD:.0%}, EI nvPM sd {cfg.MC_EI_NVPM_REL_SD:.0%}",
            f"{'':38s} {'5th pct':>12s} {'median':>12s} {'95th pct':>12s}",
            row("Fuel burn (kg)", s["fuel_kg"]), row("NOx (kg)", s["nox_kg"]),
            row("nvPM (number)", s["nvpm_num"]), row("Total mortalities", deaths_tot),
            row(f"Total environmental cost ({cfg.CURRENCY})", cost)]


def nvpm_method_lines():
    """Advanced nvPM from both pycontrails methods: MEEM2 vs T4/T2."""
    lines = ["", "## Advanced nvPM method comparison (annual, cruise)",
             f"# Method used above: {cfg.ADVANCED_NVPM_METHOD}"]
    for m in ("meem", "t4t2"):
        t = emissions.annual_totals([emissions.advanced_flight("out", nvpm_method=m),
                                     emissions.advanced_flight("back", nvpm_method=m)])
        lines.append(f"{m:5s} nvPM number = {t['nvpm_num']:.4e}   nvPM mass (kg) = {t['nvpm_mass_kg']:.4e}")
    return lines

def nox_method_lines():
    """Advanced NOx from both methods: pyCycle + P3-T3 vs FFM2."""
    lines = ["", "## Advanced NOx method comparison (annual, cruise)",
             f"# Method used above: {cfg.ADVANCED_NOX_METHOD}"]
    for m in ("p3t3", "ffm2"):
        f = [emissions.advanced_flight("out", nox_method=m), emissions.advanced_flight("back", nox_method=m)]
        t = emissions.annual_totals(f)
        ei = 1e3 * t["nox_kg"] / t["fuel_kg"]
        lines.append(f"{m:5s} EI NOx = {ei:.3f} g/kg   NOx = {t['nox_kg']:.4e} kg")
    return lines


def run(data_dir, method, out_dir, mc_samples=0):
    os.makedirs(out_dir, exist_ok=True)
    make = emissions.basic_flight if method == "basic" else emissions.advanced_flight
    flights = [make("out"), make("back")]

    bau = assess(data_dir, flights)
    saf = assess(data_dir, flights, saf=True)
    extra = []
    if method == "advanced":
        extra += nox_method_lines()
        extra += nvpm_method_lines()
        if mc_samples:
            extra += monte_carlo_lines(data_dir, mc_samples)

    write_numerical(bau, os.path.join(out_dir, "numerical.dat"),
                    f"{method.upper()} methods - business as usual (conventional jet fuel)", extra)
    write_numerical(saf, os.path.join(out_dir, "numerical_SAF.dat"),
                    f"{method.upper()} methods - sustainable aviation fuel scenario")
    write_saf_comparison(bau, saf, os.path.join(out_dir, "saf_comparison.dat"))
    make_maps(data_dir, flights, bau, out_dir)
    print(f"  wrote {out_dir}/")
    return bau


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", help="directory containing Emissions/, GC_Output/, QAEI_Contrails/")
    ap.add_argument("--mc-samples", type=int, default=cfg.MC_SAMPLES,
                    help="Monte Carlo samples for the advanced method (0 to skip)")
    a = ap.parse_args()

    print("Basic methods...")
    run(a.data_dir, "basic", "Results_Basic")
    print(f"Advanced emissions method (Poll-Schumann, NOx: {cfg.ADVANCED_NOX_METHOD}, "
          f"nvPM: {cfg.ADVANCED_NVPM_METHOD})...")
    run(a.data_dir, "advanced", "Results_Advanced", a.mc_samples)


if __name__ == "__main__":
    main()
