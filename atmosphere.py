"""International Standard Atmosphere and humidity helpers."""
import numpy as np

T0, P0 = 288.15, 101_325.0
R_AIR, GAMMA = 287.05, 1.4


def isa(alt_m):
    """Return (temperature K, pressure Pa) of the ISA at altitude alt_m (<20 km)."""
    alt_m = np.asarray(alt_m, dtype=float)
    t = np.where(alt_m < 11_000, T0 - 0.0065 * alt_m, 216.65)
    p_11 = P0 * (216.65 / T0) ** 5.25588
    p = np.where(alt_m < 11_000,
                 P0 * (t / T0) ** 5.25588,
                 p_11 * np.exp(-9.80665 * (alt_m - 11_000) / (R_AIR * 216.65)))
    return t, p


def speed_of_sound(t_k):
    return np.sqrt(GAMMA * R_AIR * t_k)


def saturation_vapour_pressure(t_k):
    """Saturation vapour pressure over liquid water, Pa (Goff-Gratch)."""
    ts = 373.16
    log10_p = (-7.90298 * (ts / t_k - 1) + 5.02808 * np.log10(ts / t_k)
               - 1.3816e-7 * (10 ** (11.344 * (1 - t_k / ts)) - 1)
               + 8.1328e-3 * (10 ** (-3.49149 * (ts / t_k - 1)) - 1)
               + np.log10(1013.246))
    return 100.0 * 10 ** log10_p


def specific_humidity(t_k, p_pa, rh):
    """Humidity ratio (kg water / kg dry air) at relative humidity rh."""
    pv = rh * saturation_vapour_pressure(t_k)
    return 0.62198 * pv / (p_pa - pv)
