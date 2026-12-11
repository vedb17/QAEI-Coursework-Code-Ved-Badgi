# QAEI coursework – airline impact assessment beyond CO2

Budget airline: Boeing 737 MAX 8 (2× CFM LEAP-1B27), London Stansted ↔ Berlin,
one round trip per day (730 flights/yr), 99% load factor.

**Advanced method: Set 1 – Emissions**
- Fuel burn: Poll-Schumann aircraft performance model (pycontrails, B38M)
- NOx: P3-T3 method, with T3/P3 from a pyCycle LEAP-1B model calibrated to the ICAO data card
- nvPM: MEEM2 (pycontrails), with T4/T2 as a cross-check
- Monte Carlo uncertainty (altitude, Mach, EI NOx, EI nvPM) propagated through Sets 1–4

## Setup

    conda activate qaei
    pip install pycontrails om-pycycle "numpy<2.5"

Tested with pycontrails 0.66.1, om-pycycle 4.4.0 and numpy 2.3.5.
pyCycle 4.4 fails on numpy ≥ 2.5.

## Run

    python main.py path/to/data

`path/to/data` must contain `Emissions/`, `GC_Output/` and `QAEI_Contrails/`.
Use `--mc-samples 0` to skip the Monte Carlo (faster).

Only `main.py` is needed to reproduce the required outputs. The pyCycle result
(`pycycle_nox.json`) is included, so `main.py` runs without pyCycle installed.

To regenerate the pyCycle result as well (optional; needs `om-pycycle` and
`numpy<2.5`, ~3 min), run it **before** `main.py`:

    python pycycle_nox.py
    python main.py path/to/data
    
## Outputs

`Results_Basic/` and `Results_Advanced/` each contain:
| File | Contents |
| `numerical.dat` | Required numerical results, business as usual |
| `numerical_SAF.dat` | Same results for the SAF scenario |
| `saf_comparison.dat` | BAU vs SAF damages, fuel cost and net benefit |
| `Fuelburn.png`, `Ozone.png`, `PM.png` | Required maps |

`Results_Advanced/numerical.dat` also includes the alternative-method results
(FFM2 NOx, T4/T2 nvPM) and the Monte Carlo percentiles.
`Results_Advanced/pycycle_nox.dat` lists the engine model at the ICAO points and
at cruise, with the data-card check.

## Code layout

| File | Purpose |
| `config.py` | All inputs and assumptions |
| `atmosphere.py` | ISA properties |
| `emissions.py` | Set 1: route, Breguet + BFFM2 (basic), Poll-Schumann + P3-T3 + MEEM2 (advanced), Monte Carlo, 1°×1°×100 m gridding |
| `pycycle_nox.py` | pyCycle engine model and P3-T3 calculation (run separately) |
| `pycycle_nox.json` | Saved P3-T3/FFM2 EI NOx ratio, read by `emissions.py` |
| `composition.py` | Set 2: scaled GEOS-Chem ozone and PM2.5 response |
| `contrails.py` | Set 3: contrail energy forcing summary |
| `impact.py` | Set 4: climate, mortality and valuation |
| `plotting.py` | cartopy maps |
| `main.py` | Runs everything |
