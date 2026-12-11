
# Route and operations
# ---------------------------------------------------------------------------
DATA_NAME = "EUR"                   # name used in the QAEI dataset
ORIGIN = ("STN", 51 + 53/60 + 6/3600, 0 + 14/60 + 6/3600)     # Tutorial 1: 51°53'06"N 000°14'06"E
DESTINATION = ("BER", 52 + 22/60, 13 + 30/60 + 12/3600)  # Tutorial 1: 52°22'00"N 013°30'12"E
FLIGHTS_PER_YEAR = 365 * 2          # one round trip per day
LOAD_FACTOR = 0.99


# Aircraft: Boeing 737 MAX 8 - Tutorial 1 data card
# ---------------------------------------------------------------------------
N_ENGINES = 2
MTOW_KG = 82_600.0           # maximum take-off weight
FUEL_CAPACITY_KG = 20_700.0  # maximum fuel
RANGE_KM = 6_500.0
N_SEATS = 178                # 12J + 166Y
CRUISE_MACH = 0.79
LIFT_TO_DRAG = 18.0          # estimated cruise L/D
MASS_PER_PAX_KG = 100.0      # Tutorial 1: 100 kg per passenger
# Tutorial 1: OEW ~ MTOW - max payload (100 kg x seats) - max fuel
OEW_KG = MTOW_KG - MASS_PER_PAX_KG * N_SEATS - FUEL_CAPACITY_KG
RESERVE_FUEL_KG = 0.0        


# Cruise conditions and Breguet constants - Tutorial 1 "basic" method
# ---------------------------------------------------------------------------
CRUISE_TEMP_K = 216.65       # T ~ -56.5 C
CRUISE_ALT_M = 10_668.0      # FL350
FUEL_LHV_J_KG = 43.2e6       # lower heating value of jet fuel
ETA_OVERALL = 0.3            # overall propulsive efficiency
CRUISE_SPECIFIC_HUMIDITY = 0.0  # q (kg/kg) in BFFM2 humidity term


# Engine: CFM LEAP-1B27 (TAPS II), ICAO EDB UID 01P20CM136 - Tutorial 1 data card.
# Order: 7%, 30%, 85%, 100% thrust (idle, approach, climb-out, take-off).
# ---------------------------------------------------------------------------
ICAO_FUEL_FLOW_KG_S = [0.095, 0.273, 0.826, 1.014]   # per engine
ICAO_EI_NOX_G_KG = [4.59, 11.59, 23.26, 55.26]
ICAO_EI_NVPM_MASS_MG_KG = [0.2, 3.2, 0.0145, 0.039]  #ICAO EDB values used
NVPM_INTERP = "loglog"       # "loglog" (Tutorial 1 method)
ICAO_EI_NVPM_NUM_PER_KG = [2.00e13, 1.11e14, 2.62e10, 2.80e10]
# BFFM2 installation correction factors for the ICAO fuel flows
BFFM2_INSTALL_CORR = [1.100, 1.020, 1.013, 1.010]
# Advanced nvPM method (pycontrails): "meem" = MEEM2
ADVANCED_NVPM_METHOD = "meem"
# Advanced NOx method: "p3t3" = pyCycle engine model + P3-T3; result saved by pycycle_nox.py in PYCYCLE_RESULT_FILE) or "ffm2"
ADVANCED_NOX_METHOD = "p3t3"
PYCYCLE_RESULT_FILE = "pycycle_nox.json"


# Fuel properties and emission indices - Tutorial 1
# ---------------------------------------------------------------------------
EI_CO2 = 3.16                 # kg CO2 per kg fuel
EI_H2O = 1.24                 # kg H2O per kg fuel
FUEL_SULPHUR_CONTENT = 600e-6  # FSC (kg S / kg fuel), implied by EI SO2 = 1.176e-3
SULPHUR_TO_SO2 = 0.98          # 98% of sulphur -> SO2 (x 64/32)
SULPHUR_TO_SO4 = 0.02          # 2% of sulphur -> SO4 (x 96/32)


# Composition (Set 2)
# ---------------------------------------------------------------------------
GC_REFERENCE_NOX_KG = 28.1e6  # the GEOS-Chem runs assume 28.1 Gg NOx / yr


# Climate (Set 3 / Set 4)
# ---------------------------------------------------------------------------
GWP100_NOX = 34.7             # Tutorial 2: Lee et al. (2021), NO2 basis
AGWP100_CO2 = 8.8e-14         # Tutorial 3/4: yr W m-2 per kg CO2
EARTH_AREA_M2 = 5.10e14
SECONDS_PER_YEAR = 365 * 24 * 3600   # Tutorial 3/4
CONTRAIL_EFFICACY = 0.42      # Tutorial 3/4: ERF/RF (Teoh et al. 2020)


# Health (Set 4) - Tutorial 4: deaths = P * f30+ * y0 * (exp(beta*dC) - 1)
# ---------------------------------------------------------------------------
FRAC_30PLUS = 0.65                    # share of population aged 30+
BETA_PM = 0.009950                    # ln(1.01) per ug m-3 (US EPA: 1% per 1 ug/m3)
BETA_O3 = 0.013103                    # ln(1.14)/10 per ppbv (14% per 10 ppbv)
BASELINE_MORT_ALLCAUSE = 0.007        # all-cause, adults 30+, per person per year
BASELINE_MORT_RESP = 490e-6           # respiratory, ~490 per million per year


# Valuation (Set 4) - Tutorial 4 (all USD 2024)
# ---------------------------------------------------------------------------
CURRENCY = "USD2024"
SCC_PER_TCO2 = 226.0          # US EPA 2023 ($190 in USD2020)
VSL = 17.1e6                  # 7.4M USD2006 x 1.49 (deflator) x 1.86^0.7 (income growth)


# ---------------------------------------------------------------------------
# SAF scenario (from the brief)
# ---------------------------------------------------------------------------
SAF_NOX_FACTOR = 0.95         # 5% less NOx
SAF_NVPM_FACTOR = 0.50        # 50% fewer particles
SAF_FUEL_PRICE_FACTOR = 2.0   # costs twice as much as jet fuel
JET_FUEL_PRICE_PER_KG = 1.153  # USD/kg: IATA Jet Fuel Price Monitor, Europe & CIS, week ending 4 Dec 2026 ($1,152.88/t)
# Fewer soot particles -> fewer, larger ice crystals -> shorter-lived contrails.
# Burkhardt et al. (2018, npj Clim. Atmos. Sci.): a 50% cut in ice crystal number
# reduces contrail cirrus radiative forcing by ~20%.
SAF_CONTRAIL_EF_FACTOR = 0.8


# Advanced-method uncertainty (Monte Carlo)
# ---------------------------------------------------------------------------
MC_SAMPLES = 200
MC_ALT_RANGE_M = (10_058.0, 11_887.0)   # FL330 - FL390
MC_MACH_RANGE = (0.76, 0.80)
MC_EI_NOX_REL_SD = 0.10                 # 1-sigma relative error on EI NOx
MC_EI_NVPM_REL_SD = 0.30                # 1-sigma relative error on EI nvPM
