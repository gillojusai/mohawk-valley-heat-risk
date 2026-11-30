"""Core logic of the Mohawk Valley heat risk page.

No Streamlit in this file, so the logic can be tested alone.
Everything here follows the notebook (cells 43 to 48): same features, same cut points
(they are read from final_files/settings.json), same stress rule.
"""
import io
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from pandas.tseries.holiday import USFederalHolidayCalendar

PREV_API = "https://previous-runs-api.open-meteo.com/v1/forecast"
LIVE_API = "https://api.open-meteo.com/v1/forecast"
NYISO_URL = "https://mis.nyiso.com/public/csv/palIntegrated/{day}palIntegrated.csv"
NYISO_ZIP_URL = "https://mis.nyiso.com/public/csv/palIntegrated/{day}palIntegrated_csv.zip"
ZONE = "MHK VL"
# one weather point for each of the other two counties (Oneida uses the Utica point saved in settings.json)
COUNTY_POINTS = {"Herkimer": (43.03, -74.99), "Otsego": (42.70, -74.92)}
TIMEZONE = "America/New_York"
LEVELS = ["Low", "Moderate", "High", "Extreme"]


@dataclass
class Assets:
    cfg: dict               # settings.json: features, cut points, correction rules
    d1: xgb.XGBRegressor    # model for tomorrow (weather + calendar + past load)
    nh: xgb.XGBRegressor    # model for days 2 to 7 (weather + calendar)
    peaks: np.ndarray       # sorted summer peaks 2018 to 2024, to turn MW into stress
    tracts: pd.DataFrame    # vulnerability of each census tract
    counties: pd.DataFrame  # vulnerability of each county (population weighted)
    history: pd.Series      # daily peak load, date -> MW (for replay and for the lags)
    holidays: set           # US federal holidays


def load_assets(folder):
    folder = Path(folder)
    cfg = json.loads((folder / "settings.json").read_text())
    d1 = xgb.XGBRegressor()
    d1.load_model(str(folder / "final_nextday_model.json"))
    nh = xgb.XGBRegressor()
    nh.load_model(str(folder / "final_weather_model.json"))
    history = (pd.read_csv(folder / "daily_peak_load.csv", parse_dates=["date"])
               .set_index("date")["peak_load"].sort_index())
    holidays = set(pd.to_datetime(USFederalHolidayCalendar().holidays(start="2018-01-01", end="2031-12-31")))
    return Assets(cfg=cfg, d1=d1, nh=nh,
                  peaks=np.load(folder / "all_peaks.npy"),
                  tracts=pd.read_csv(folder / "vulnerability_tracts.csv"),
                  counties=pd.read_csv(folder / "county_table.csv", index_col=0),
                  history=history, holidays=holidays)


# ---------- stress and level ----------
def stress_of_load(mw, peaks):
    """Share of the 2018 to 2024 summer peaks that are lower than or equal to this load (same as the notebook)."""
    return np.searchsorted(peaks, mw, side="right") / len(peaks)


def level_of(stress, cfg):
    if pd.isna(stress):
        return "Off season"
    return str(pd.cut([stress], bins=[-0.01, cfg["moderate_line"], cfg["warning_line"], cfg["extreme_line"], 1.0],
                      labels=LEVELS)[0])


# ---------- weather ----------
def fetch_hourly(url, hourly, lat, lon, **extra):
    params = {"latitude": lat, "longitude": lon, "hourly": hourly,
              "temperature_unit": "fahrenheit", "timezone": TIMEZONE, **extra}
    # the weather service is sometimes slow, so we try up to 3 times (slow answers and server errors only)
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=20)
            r.raise_for_status()
            break
        except requests.exceptions.HTTPError as e:
            code = e.response.status_code if e.response is not None else 0
            if attempt == 2 or (code < 500 and code != 429):   # a real mistake (like a bad date) is not retried
                raise
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            if attempt == 2:
                raise
        time.sleep(2 * (attempt + 1))
    h = pd.DataFrame(r.json()["hourly"])
    h["date"] = pd.to_datetime(h["time"]).dt.floor("D")
    return h


def daily_weather(h, temp_col, dew_col, cfg):
    g = h.groupby("date")
    out = pd.DataFrame({"temp_max": g[temp_col].max(), "temp_min": g[temp_col].min(),
                        "dew_point": g[dew_col].mean()})
    out["cdd"] = (out["temp_max"] - cfg["balance_point"]).clip(lower=0)
    return out


def add_calendar(df, holidays):
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    df["is_holiday"] = [int(day in holidays) for day in df.index]
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    return df


# ---------- live load from NYISO ----------
def _read_nyiso_csv(file_like):
    """One NYISO file -> rows of (date, load) for our zone only."""
    df = pd.read_csv(file_like)
    df = df[df["Name"] == ZONE]
    ts = pd.to_datetime(df["Time Stamp"])
    return pd.DataFrame({"date": ts.dt.normalize().values, "load": df["Integrated Load"].astype(float).values})


def _complete_day_peaks(frames):
    """Daily peak (MW) from the rows, keeping complete days only (23 to 25 hours)."""
    if not frames:
        return pd.Series(dtype=float)
    g = pd.concat(frames).groupby("date")["load"].agg(["max", "count"])
    return g.loc[g["count"] >= 23, "max"]


def fetch_nyiso_recent(end_day, days_back=40, get=None):
    """Daily peak load (MW) of the Mohawk Valley zone for the last days, complete days only.

    NYISO keeps the daily files for only about 10 days, so older days are read from the monthly zip files.
    Where both exist, the daily file wins (it is the newest).
    """
    get = get or requests.get
    end_day = pd.Timestamp(end_day).normalize()
    days = pd.date_range(end=end_day, periods=days_back)

    # 1. monthly zip files (older days)
    zip_frames = []
    for month_start in sorted({d.replace(day=1) for d in days}):
        try:
            r = get(NYISO_ZIP_URL.format(day=month_start.strftime("%Y%m%d")), timeout=60)
            if r.status_code != 200:
                continue
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                for name in z.namelist():
                    zip_frames.append(_read_nyiso_csv(z.open(name)))
        except Exception:
            continue

    # 2. daily files (the newest days)
    daily_frames = []
    for day in days[-12:]:
        try:
            r = get(NYISO_URL.format(day=day.strftime("%Y%m%d")), timeout=30)
            if r.status_code != 200:
                continue
            daily_frames.append(_read_nyiso_csv(io.StringIO(r.text)))
        except Exception:
            continue

    peaks = _complete_day_peaks(daily_frames).combine_first(_complete_day_peaks(zip_frames))
    if peaks.empty:
        raise RuntimeError("no NYISO load files could be read")
    peaks = peaks[(peaks.index >= days[0]) & (peaks.index <= end_day)].sort_index()
    if peaks.empty:
        raise RuntimeError("no NYISO load files could be read")
    return peaks.rename("peak_load")


# ---------- the 7 day forecast ----------
def recent_bias(assets, h_prev, d, load_series):
    """Average error (actual minus predicted) of the last days, for one lead. Same rule as notebook cell 46."""
    cfg = assets.cfg
    w = add_calendar(daily_weather(h_prev, f"temperature_2m_previous_day{d}", f"dew_point_2m_previous_day{d}", cfg),
                     assets.holidays)
    w = w[w["month"].isin(cfg["summer_months"]) & w.index.isin(load_series.index)]
    if d == 1:
        w["load_yesterday"] = [load_series.get(day - pd.Timedelta(days=1), np.nan) for day in w.index]
        w["load_lastweek"] = [load_series.get(day - pd.Timedelta(days=7), np.nan) for day in w.index]
        model, cols = assets.d1, cfg["d1_features"]
    else:
        model, cols = assets.nh, cfg["nh_features"]
    w = w.dropna(subset=cols)
    if len(w) < cfg["bias_min_days"]:
        return 0.0, len(w)
    err = load_series.reindex(w.index).values - model.predict(w[cols])
    return float(err.mean()), len(w)


def _weather_for(assets, targets, lat, lon, live, fetcher):
    """Daily weather for the 7 target days at one place. Returns None when a value is missing."""
    cfg = assets.cfg
    if live:
        h = fetcher(LIVE_API, "temperature_2m,dew_point_2m", lat, lon, past_days=2, forecast_days=8)
        wx = daily_weather(h, "temperature_2m", "dew_point_2m", cfg).reindex(targets)
    else:
        hv = ",".join(f"{v}_previous_day{k}" for k in range(1, 8) for v in ("temperature_2m", "dew_point_2m"))
        h = fetcher(PREV_API, hv, lat, lon, start_date=targets[0].strftime("%Y-%m-%d"),
                    end_date=targets[-1].strftime("%Y-%m-%d"))
        wx = pd.concat([daily_weather(h, f"temperature_2m_previous_day{k}", f"dew_point_2m_previous_day{k}", cfg)
                        .loc[[T]] for k, T in enumerate(targets, 1)])
    if wx[["temp_max", "temp_min", "dew_point"]].isna().any().any():
        return None
    wx = add_calendar(wx, assets.holidays)
    wx["lead"] = range(1, 8)
    return wx


def _predict(assets, wx, load_series):
    """Predicted peak load (MW) for each of the 7 days, before the correction."""
    cfg = assets.cfg
    preds = []
    for T, row in wx.iterrows():
        if row["lead"] == 1:
            x = wx.loc[[T]].copy()
            x["load_yesterday"] = load_series.get(T - pd.Timedelta(days=1), np.nan)
            x["load_lastweek"] = load_series.get(T - pd.Timedelta(days=7), np.nan)
            preds.append(float(assets.d1.predict(x[cfg["d1_features"]])[0]))
        else:
            preds.append(float(assets.nh.predict(wx.loc[[T], cfg["nh_features"]])[0]))
    return preds


def _stress_and_level(assets, final_load, index):
    """Stress and level of each day; days after September get none."""
    cfg = assets.cfg
    in_season = index.month.isin(cfg["summer_months"])
    stress = np.where(in_season, stress_of_load(np.asarray(final_load), assets.peaks), np.nan)
    return stress, [level_of(s, cfg) for s in stress]


def run_forecast(assets, issue_day, load_series, live, fetcher=fetch_hourly):
    """Forecast the 7 days after issue_day (the last complete load day).

    Returns a dict with status "ok", "off_season" or "weather_missing".
    live=True uses today's weather forecast; live=False replays a past date with the 'previous runs' forecasts.
    """
    cfg = assets.cfg
    lat, lon = cfg["weather_lat"], cfg["weather_lon"]
    L = pd.Timestamp(issue_day).normalize()

    # season guard: the models were trained on May to September only
    if L.month not in cfg["summer_months"]:
        return {"status": "off_season", "L": L}

    targets = [L + pd.Timedelta(days=k) for k in range(1, 8)]
    try:
        wx = _weather_for(assets, targets, lat, lon, live, fetcher)
    except (KeyError, ValueError):
        return {"status": "weather_missing", "L": L}
    if wx is None:
        return {"status": "weather_missing", "L": L}

    # recent errors for the correction (leads in settings, 1 to 3)
    hp = ",".join(f"{v}_previous_day{k}" for k in (1, 2, 3) for v in ("temperature_2m", "dew_point_2m"))
    start = (L - pd.Timedelta(days=cfg["bias_lookback_days"] - 1)).strftime("%Y-%m-%d")
    h_prev = fetcher(PREV_API, hp, lat, lon, start_date=start, end_date=L.strftime("%Y-%m-%d"))
    corr = {}
    for d in cfg["bias_correction_leads"]:
        corr[d] = recent_bias(assets, h_prev, d, load_series)

    # predictions
    preds = _predict(assets, wx, load_series)
    wx["pred_load"] = preds
    wx["correction"] = [corr.get(l, (0.0, 0))[0] for l in wx["lead"]]
    wx["final_load"] = wx["pred_load"] + wx["correction"]

    # days after September are outside what the models know, so they get no stress
    in_season = wx.index.month.isin(cfg["summer_months"])
    wx["stress"], wx["level"] = _stress_and_level(assets, wx["final_load"].values, wx.index)
    wx["note"] = np.where(wx["lead"].isin(cfg["outlook_leads"]), "outlook", "")
    wx.loc[~in_season, "note"] = "outside season"
    if not live:
        wx["real_load"] = [load_series.get(T, np.nan) for T in wx.index]
        wx["real_stress"] = [stress_of_load(v, assets.peaks) if pd.notna(v) else np.nan for v in wx["real_load"]]
        wx["real_level"] = [level_of(s, cfg) if pd.notna(s) else "" for s in wx["real_stress"]]

    # each county gets its own temperature, so its own stress. The model is the same and the correction is
    # the zone correction (made with the Utica weather), so the difference between counties is the weather only.
    by_county = {"Oneida": wx[["temp_max", "final_load", "stress", "level"]].copy()}
    for name, (c_lat, c_lon) in COUNTY_POINTS.items():
        try:
            wc = _weather_for(assets, targets, c_lat, c_lon, live, fetcher)
        except Exception:
            wc = None
        if wc is None:
            by_county[name] = None          # the page says that this county's weather is missing
            continue
        wc["final_load"] = np.array(_predict(assets, wc, load_series)) + wx["correction"].values
        wc["stress"], wc["level"] = _stress_and_level(assets, wc["final_load"].values, wc.index)
        by_county[name] = wc[["temp_max", "final_load", "stress", "level"]].copy()
    return {"status": "ok", "L": L, "wx": wx, "corrections": corr, "by_county": by_county}


# ---------- risk = stress x vulnerability ----------
def _county_key(name):
    return str(name).replace("County", "").strip().title()


def county_risk(assets, stress):
    """stress is one number for all counties, or a dict county -> stress."""
    if isinstance(stress, dict):
        st_ = pd.Series({_county_key(c): stress.get(_county_key(c), np.nan) for c in assets.counties.index},
                        index=assets.counties.index)
        return (assets.counties["vuln_weighted"] * st_).rename("risk")
    return (assets.counties["vuln_weighted"] * stress).rename("risk")


def tract_risk(assets, stress, top=10):
    """stress is one number for all tracts, or a dict county -> stress (each tract gets its own county's stress)."""
    t = assets.tracts.copy()
    if isinstance(stress, dict):
        t["stress"] = t["county"].map(lambda c: stress.get(_county_key(c), np.nan))
    else:
        t["stress"] = stress
    t["risk"] = t["stress"] * t["vulnerability"]
    return t.sort_values("risk", ascending=False).head(top)
