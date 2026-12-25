"""Canadian Forest Fire Weather Index System (Van Wagner, 1987), vectorised.

Inputs are noon local standard time readings: temperature (C), relative humidity (%),
10 m wind (km/h) and 24 h rain (mm). Day-length factors are the standard tables, which
suit mid northern latitudes; other latitudes need different tables.
"""

import numpy as np

FFMC0, DMC0, DC0 = 85.0, 6.0, 15.0  # standard spring start-up values
_DMC_DAYLENGTH = np.array([6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0])
_DC_DAYLENGTH = np.array([-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6])


def _moisture_from_ffmc(ffmc):
    return 147.2 * (101 - ffmc) / (59.5 + ffmc)


def fine_fuel_moisture_code(temp, rh, wind, rain, prev):
    """FFMC: moisture of litter and fine fuels (0-101)."""
    temp, rh, wind, rain, prev = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (temp, rh, wind, rain, prev)))
    rh = np.minimum(rh, 100.0)
    mo = _moisture_from_ffmc(prev)
    rf = np.maximum(rain - 0.5, 1e-9)
    wetted = mo + 42.5 * rf * np.exp(-100 / (251 - mo)) * (1 - np.exp(-6.93 / rf))
    wetted = wetted + np.where(mo > 150, 0.0015 * (mo - 150) ** 2 * np.sqrt(rf), 0.0)
    mo = np.where(rain > 0.5, np.minimum(wetted, 250.0), mo)

    warm = 0.18 * (21.1 - temp) * (1 - np.exp(-0.115 * rh))
    ed = 0.942 * rh**0.679 + 11 * np.exp((rh - 100) / 10) + warm
    ew = 0.618 * rh**0.753 + 10 * np.exp((rh - 100) / 10) + warm
    speed = 0.581 * np.exp(0.0365 * temp)
    dry_h, wet_h = rh / 100, (100 - rh) / 100
    kd = speed * (0.424 * (1 - dry_h**1.7) + 0.0694 * np.sqrt(wind) * (1 - dry_h**8))
    kw = speed * (0.424 * (1 - wet_h**1.7) + 0.0694 * np.sqrt(wind) * (1 - wet_h**8))
    m = np.where(mo > ed, ed + (mo - ed) * 10**-kd,
                 np.where(mo < ew, ew - (ew - mo) * 10**-kw, mo))
    return np.clip(59.5 * (250 - m) / (147.2 + m), 0, 101)


def duff_moisture_code(temp, rh, rain, prev, month):
    """DMC: moisture of loosely compacted organic layers."""
    temp, rh, rain, prev = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (temp, rh, rain, prev)))
    rh = np.minimum(rh, 100.0)
    re = 0.92 * rain - 1.27
    mo = 20 + np.exp(5.6348 - prev / 43.43)
    p = np.maximum(prev, 1e-9)
    b = np.where(prev <= 33, 100 / (0.5 + 0.3 * prev),
                 np.where(prev <= 65, 14 - 1.3 * np.log(p), 6.2 * np.log(p) - 17.2))
    safe_re = np.maximum(re, 0)
    mr = mo + 1000 * safe_re / (48.77 + b * safe_re)
    after_rain = np.maximum(244.72 - 43.43 * np.log(np.maximum(mr - 20, 1e-9)), 0)
    start = np.where(rain > 1.5, after_rain, prev)
    day_len = _DMC_DAYLENGTH[np.asarray(month) - 1]
    k = 1.894 * (np.maximum(temp, -1.1) + 1.1) * (100 - rh) * day_len * 1e-6
    return start + 100 * k


def drought_code(temp, rain, prev, month):
    """DC: moisture of deep, compact organic layers."""
    temp, rain, prev = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (temp, rain, prev)))
    rd = 0.83 * rain - 1.27
    q = 800 * np.exp(-prev / 400) + 3.937 * rd
    after_rain = np.maximum(400 * np.log(800 / np.maximum(q, 1e-9)), 0)
    start = np.where(rain > 2.8, after_rain, prev)
    v = 0.36 * (np.maximum(temp, -2.8) + 2.8) + _DC_DAYLENGTH[np.asarray(month) - 1]
    return start + 0.5 * np.maximum(v, 0)


def initial_spread_index(ffmc, wind):
    m = _moisture_from_ffmc(np.asarray(ffmc, dtype=float))
    f_f = 91.9 * np.exp(-0.1386 * m) * (1 + m**5.31 / 4.93e7)
    return 0.208 * np.exp(0.05039 * np.asarray(wind, dtype=float)) * f_f


def buildup_index(dmc, dc):
    dmc, dc = np.asarray(dmc, dtype=float), np.asarray(dc, dtype=float)
    total = np.maximum(dmc + 0.4 * dc, 1e-9)
    low = 0.8 * dmc * dc / total
    high = dmc - (1 - 0.8 * dc / total) * (0.92 + (0.0114 * dmc) ** 1.7)
    return np.maximum(np.where(dmc <= 0.4 * dc, low, high), 0)


def fire_weather_index(isi, bui):
    isi, bui = np.asarray(isi, dtype=float), np.asarray(bui, dtype=float)
    f_d = np.where(bui <= 80, 0.626 * bui**0.809 + 2, 1000 / (25 + 108.64 * np.exp(-0.023 * bui)))
    b = 0.1 * isi * f_d
    log_b = np.log(np.maximum(b, 1.0))
    return np.where(b > 1, np.exp(2.72 * (0.434 * log_b) ** 0.647), b)


def fwi_day(temp, rh, wind, rain, month, ffmc=FFMC0, dmc=DMC0, dc=DC0) -> dict:
    """Advance one day; returns the six components."""
    ffmc = fine_fuel_moisture_code(temp, rh, wind, rain, ffmc)
    dmc = duff_moisture_code(temp, rh, rain, dmc, month)
    dc = drought_code(temp, rain, dc, month)
    isi, bui = initial_spread_index(ffmc, wind), buildup_index(dmc, dc)
    return {"ffmc": ffmc, "dmc": dmc, "dc": dc, "isi": isi, "bui": bui,
            "fwi": fire_weather_index(isi, bui)}


def fwi_series(temp, rh, wind, rain, months) -> dict[str, np.ndarray]:
    """Run day by day along axis 0. Extra axes (e.g. zones) are independent."""
    temp, rh, wind, rain = (np.asarray(v, dtype=float) for v in (temp, rh, wind, rain))
    out = {k: np.empty(temp.shape) for k in ("ffmc", "dmc", "dc", "isi", "bui", "fwi")}
    state = (FFMC0, DMC0, DC0)
    for i, month in enumerate(months):
        day = fwi_day(temp[i], rh[i], wind[i], rain[i], int(month), *state)
        state = day["ffmc"], day["dmc"], day["dc"]
        for k, v in day.items():
            out[k][i] = v
    return out
