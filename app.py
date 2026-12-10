"""Mohawk Valley heat and health risk page (Streamlit).

Risk = demand stress (how hard the grid is pushed) x vulnerability (how hard heat hits people).
Public data only: NYISO load, Open-Meteo weather, US Census ACS.
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="Mohawk Valley Heat and Health Risk", layout="wide")

FILES = Path(__file__).parent / "final_files"
LEVEL_COLORS = {"Low": "#d9f2d9", "Moderate": "#fff3b0", "High": "#ffd1a1", "Extreme": "#ff9c9c"}


@st.cache_resource
def get_assets():
    return core.load_assets(FILES)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_hourly(url, hourly, lat, lon, **extra):
    return core.fetch_hourly(url, hourly, lat, lon, **extra)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_recent_load(end_day):
    return core.fetch_nyiso_recent(end_day)


def level_style(value):
    return f"background-color: {LEVEL_COLORS.get(value, 'white')}; color: black"


A = get_assets()
cfg = A.cfg
today = pd.Timestamp.now(tz=core.TIMEZONE).tz_localize(None).normalize()
season_now = today.month in cfg["summer_months"]

# ---------- header ----------
st.title("Heat, Power and People at Risk")
st.caption("Mohawk Valley region: Oneida, Herkimer and Otsego counties, New York. "
           "Risk = grid stress x how vulnerable people are. Public data only.")

if season_now:
    st.success("It is heat season (May to September). The live forecast is available.")
else:
    st.info("It is winter now. This tool is mainly for the hot season (May to September), when air conditioners push the "
            "electricity grid hard. So the live forecast is switched off. You can still see how it works on a past "
            "summer date below.")

# ---------- sidebar ----------
with st.sidebar:
    st.header("What do you want to see?")
    mode = st.radio("Mode", ["Past summer date (replay)", "Live forecast"], index=1 if season_now else 0)
    replay_date = None
    if mode.startswith("Past"):
        hist = A.history
        ok_days = hist.index[(hist.index >= "2025-05-01") & hist.index.month.isin(cfg["summer_months"])]
        default = pd.Timestamp("2026-07-09") if pd.Timestamp("2026-07-09") in ok_days else ok_days.max()
        replay_date = pd.Timestamp(st.date_input("Forecast made on the evening of", value=default,
                                                 min_value=ok_days.min(), max_value=ok_days.max()))
        st.caption("Replay uses the real weather forecasts of that time. The final models have already seen "
                   "summer 2025 and 2026, so replay looks a little better than real life. It only shows how the "
                   "steps work.")
    st.divider()
    st.caption("Sai Praneeth Gilloju, DSA 598 Capstone, SUNY Polytechnic Institute")

# ---------- forecast ----------
try:
    if mode.startswith("Past"):
        if replay_date not in A.history.index:
            st.error("There is no load data for that date. Please pick another day.")
            st.stop()
        with st.spinner("Getting the weather forecasts of that time..."):
            res = core.run_forecast(A, replay_date, A.history, live=False, fetcher=cached_hourly)
    else:
        with st.spinner("Getting the latest load and the weather forecast..."):
            recent = cached_recent_load(today.strftime("%Y-%m-%d"))
            load_series = pd.concat([A.history, recent]).groupby(level=0).last()
            res = core.run_forecast(A, recent.index.max(), load_series, live=True, fetcher=cached_hourly)
except Exception as e:  # network problems should not crash the page
    st.error("Could not get the data right now. Please try again in a few minutes.")
    st.caption(f"Technical note: {type(e).__name__}")
    st.stop()

if res["status"] == "off_season":
    st.warning(f"The last complete load day is {res['L'].date()}, which is outside the heat season (May to "
               "September). The models know only these months, so no live forecast is shown. "
               "Choose 'Past summer date (replay)' in the left menu to see how the page works.")
    st.stop()
if res["status"] == "weather_missing":
    st.warning("The weather forecast is missing for some days, so no forecast is shown. Please try again later.")
    st.stop()

wx = res["wx"]
replay = mode.startswith("Past")

# ---------- each county has its own temperature, so its own stress ----------
by = res["by_county"]
county_names = list(A.counties.index)
keys = {name: core._county_key(name) for name in county_names}


def county_stress_for(day):
    """Stress and max temp of each county on one day. A county with no weather uses the zone stress."""
    zone_stress = float(wx.loc[day, "stress"])
    stress_by, temp_by, missing = {}, {}, []
    for name in county_names:
        tbl = by.get(keys[name])
        if tbl is None or pd.isna(tbl.loc[day, "stress"]):
            stress_by[keys[name]], temp_by[keys[name]] = zone_stress, np.nan
            missing.append(name)
        else:
            stress_by[keys[name]], temp_by[keys[name]] = float(tbl.loc[day, "stress"]), float(tbl.loc[day, "temp_max"])
    return stress_by, temp_by, missing


# ---------- summary ----------
st.subheader("Summary")
valid = wx.dropna(subset=["stress"])
if valid.empty:
    st.info("All seven days are outside the heat season, so there is no summary.")
else:
    first_day = valid.index[0]
    s_by, t_by, _ = county_stress_for(first_day)
    risk_now = core.county_risk(A, s_by)
    top_county = risk_now.idxmax()
    st.caption(f"First day of the outlook: **{first_day.strftime('%A %d %B %Y')}** (Mohawk Valley region)")
    b1, b2, b3 = st.columns(3)
    b1.metric("Max temperature (F), forecast", f"{wx.loc[first_day, 'temp_max']:.0f}")
    b2.metric("Grid stress (0 to 1)", f"{wx.loc[first_day, 'stress']:.2f}",
              help="Stress says how busy the grid is compared with past summer days.")
    b2.caption(f"Stress level: {wx.loc[first_day, 'level']}")
    b3.metric("Highest county risk (0 to 1)", f"{risk_now.max():.2f}",
              help="Risk = the county's stress x the county's vulnerability.")
    b3.caption(f"{top_county} County, on this day. Higher means more at risk.")
st.divider()

st.subheader(f"Seven day outlook, made after the load of {res['L'].strftime('%A %d %B %Y')} is known")
st.caption("This table is for the **whole Mohawk Valley region**, because the grid load is known for the whole region "
           "only. **Stress** = how busy the grid is compared with past summer days, from 0 to 1. "
           "Max temperature is the weather forecast.")

# ---------- table ----------
show = pd.DataFrame({"Date": wx.index.strftime("%a %d %b"), "Days ahead": wx["lead"].values,
                     "Max temp (F)": wx["temp_max"].round(1).values,
                     "Forecast load (MW)": wx["final_load"].round(0).values})
if replay:
    show["Real load (MW)"] = wx["real_load"].round(0).values
show["Forecast stress (0 to 1)"] = wx["stress"].round(2).values
if replay:
    show["Real stress (0 to 1)"] = wx["real_stress"].round(2).values
show["Forecast stress level"] = wx["level"].values
if replay:
    show["Real stress level"] = wx["real_level"].values
note_col = wx["note"].astype(str).str.strip().replace("nan", "")
if note_col.any():
    show["Note"] = wx["note"].values
fmt = {"Max temp (F)": "{:.1f}", "Forecast load (MW)": "{:,.0f}", "Real load (MW)": "{:,.0f}",
       "Forecast stress (0 to 1)": "{:.2f}", "Real stress (0 to 1)": "{:.2f}"}
styler = show.style.format({k: v for k, v in fmt.items() if k in show.columns}, na_rep="")
cols_to_color = ["Forecast stress level"] + (["Real stress level"] if replay else [])
color_cells = styler.map if hasattr(styler, "map") else styler.applymap   # newer pandas has .map, older has .applymap
styler = color_cells(level_style, subset=cols_to_color)
st.dataframe(styler, hide_index=True, use_container_width=True)
if replay:
    st.caption("Real load and real stress are shown because this past day has already happened. For a live forecast "
               "they do not exist yet, so they are not shown.")
st.caption("Days 5 to 7 are an outlook, not a firm warning: the further away the day, the less sure the weather forecast.")

chart = pd.DataFrame({"Date": wx.index.strftime("%a %d %b"), "Forecast stress": wx["stress"].values})
if replay:
    chart["Real stress"] = wx["real_stress"].values
date_order = list(chart["Date"])
long_chart = chart.melt(id_vars="Date", var_name="Series", value_name="Stress")
bars = alt.Chart(long_chart).mark_bar().encode(
    x=alt.X("Date:N", sort=date_order, title=None, axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("Series:N"),
    y=alt.Y("Stress:Q", scale=alt.Scale(domain=[0, 1.05]), title="Stress (0 to 1)"),
    color=alt.Color("Series:N", scale=alt.Scale(domain=["Forecast stress", "Real stress"], range=["#2a66c1", "#93c5fa"]),
                    legend=alt.Legend(title=None, orient="bottom")),
    tooltip=["Date", "Series", alt.Tooltip("Stress:Q", format=".2f")])
line = alt.Chart(pd.DataFrame({"y": [cfg["warning_line"]]})).mark_rule(strokeDash=[5, 4], color="#e8871e", size=2).encode(y="y:Q")
st.altair_chart((bars + line).properties(height=300), use_container_width=True)
st.caption(f"Dotted orange line: stress {cfg['warning_line']:.2f}, where the High level starts.")

corr = res["corrections"]
with st.expander("Recent correction used in this forecast"):
    st.write("Before each forecast the page checks how wrong the model was in the last 3 weeks and shifts days 1 to 3 "
             "by that average. This follows the load level, which drifts from year to year.")
    st.table(pd.DataFrame({"Day ahead": list(corr.keys()),
                           "Shift (MW)": [round(v[0], 1) for v in corr.values()],
                           "Recent days used": [v[1] for v in corr.values()]}))

# ---------- county by county ----------
st.subheader("Temperature and stress, county by county")
st.caption("Same days as above, now split by county. These columns follow the mode and date chosen in the left menu.")
cols = {"Date": wx.index.strftime("%a %d %b")}
for name in county_names:
    tbl = by.get(keys[name])
    cols[f"{name} max temp (F)"] = tbl["temp_max"].round(1).values if tbl is not None else [np.nan] * len(wx)
for name in county_names:
    tbl = by.get(keys[name])
    cols[f"{name} stress"] = tbl["stress"].round(2).values if tbl is not None else [np.nan] * len(wx)
cty = pd.DataFrame(cols)
stress_cols = [f"{name} stress" for name in county_names]

def stress_style(v):
    return level_style(core.level_of(v, cfg) if pd.notna(v) else "")

cty_style = cty.style.format({c: "{:.2f}" for c in stress_cols} | {f"{n} max temp (F)": "{:.1f}" for n in county_names}, na_rep="")
cty_style = (cty_style.map if hasattr(cty_style, "map") else cty_style.applymap)(stress_style, subset=stress_cols)
st.dataframe(cty_style, hide_index=True, use_container_width=True)
st.caption("Each county uses the weather forecast of its own place: Utica for Oneida, Herkimer village for Herkimer, "
           "Cooperstown for Otsego. The same model turns each temperature into a stress.")

# ---------- risk ----------
st.subheader("Total risk level by county")
st.caption("Risk = the county's stress x how vulnerable its people are. Risk is from 0 to 1. "
           "Higher means more at risk.")
if valid.empty:
    st.stop()
top_day = valid["stress"].idxmax()
labels = list(valid.index.strftime("%a %d %b"))
pick = st.selectbox("Choose a day (this changes only the risk section below)", labels,
                    index=labels.index(top_day.strftime("%a %d %b")))
day = valid.index[valid.index.strftime("%a %d %b") == pick][0]

stress_by, temp_by, missing = county_stress_for(day)
if missing:
    st.warning("The weather forecast for " + ", ".join(missing) + " is missing, so the stress made with the Utica "
               "weather is used for it.")
st.write(f"Risk on **{pick}** = the county's stress x the county's vulnerability.")

county_vals = core.county_risk(A, stress_by)
county_choice = st.selectbox("Choose a county", ["All three counties"] + county_names)

def county_line(name):
    k = keys[name]
    t = f"{temp_by[k]:.0f} F, " if pd.notna(temp_by[k]) else ""
    return f"Max temp {t}stress {stress_by[k]:.2f} ({core.level_of(stress_by[k], cfg)})"

if county_choice == "All three counties":
    boxes = st.columns(3)
    for col, name in zip(boxes, county_names):
        col.metric(f"{name} County risk", f"{county_vals[name]:.2f}",
                   help="the county's stress x the population-weighted vulnerability of the county")
        col.caption(county_line(name))
    tmin, tmax = A.tracts["vulnerability"].min(), A.tracts["vulnerability"].max()
    st.caption(f"The three county scores are close to each other, but tracts differ a lot ({tmin:.2f} to {tmax:.2f}). "
               "So the tract list below is the most useful part.")
else:
    st.metric(f"{county_choice} County risk", f"{county_vals[county_choice]:.2f}",
              help="the county's stress x the population-weighted vulnerability of the county")
    st.caption(county_line(county_choice))

def _norm(x):
    return str(x).replace("County", "").strip().lower()

all_tr = core.tract_risk(A, stress_by, len(A.tracts))
if county_choice != "All three counties":
    all_tr = all_tr[all_tr["county"].map(_norm) == _norm(county_choice)]
if all_tr.empty:
    st.info("No scored tracts found for this county.")
    st.stop()
top_n = st.slider("How many tracts to show", 5, 25, 10)
tr = all_tr.head(top_n)
st.dataframe(tr[["name", "county", "population", "sensitivity", "adaptive_capacity", "vulnerability", "stress", "risk"]]
             .rename(columns={"name": "Census tract", "county": "County", "population": "People",
                              "sensitivity": "Sensitivity", "adaptive_capacity": "Adaptive capacity",
                              "vulnerability": "Vulnerability", "stress": "Stress", "risk": "Risk"})
             .style.format({"Sensitivity": "{:.2f}", "Adaptive capacity": "{:.2f}", "Vulnerability": "{:.2f}",
                            "Stress": "{:.2f}", "Risk": "{:.2f}", "People": "{:,.0f}"}),
             hide_index=True, use_container_width=True)

# ---------- explanations ----------
with st.expander("How to read this page"):
    st.markdown(f"""
**Stress** says how high the day's peak load is compared with the summer peaks of 2018 to 2024.
A stress of 0.90 means the load is higher than 90 out of 100 past summer peaks.

| Level | Stress |
|---|---|
| Low | below {cfg['moderate_line']:.2f} |
| Moderate | {cfg['moderate_line']:.2f} to {cfg['warning_line']:.2f} |
| High | {cfg['warning_line']:.2f} to {cfg['extreme_line']:.2f} |
| Extreme | {cfg['extreme_line']:.2f} and above |

A **warning** starts at High (stress {cfg['warning_line']:.2f}). The line was chosen by testing on summers 2025 and 2026.
**Vulnerability** (0 to 1) comes from 8 Census indicators per tract: age 65 and over, 65 and over living alone,
disability, poverty, low income, renters, old housing and no vehicle. **Risk** = stress x vulnerability. It is from
0 to 1, and higher means more at risk. Risk is high only when the grid is stressed and the people there are vulnerable.
""")

with st.expander("What this page cannot do (please read)"):
    st.markdown(f"""
- The electricity load is for the **whole Mohawk Valley zone** (one number for all three counties). Each county uses
  the temperature of **one point**: Utica, Herkimer village and Cooperstown. The model learned from the Utica
  weather, so the stress of Herkimer and Otsego is an estimate: it shows how the same model reacts to their
  own temperature.
- The model is trained on May to September only, so it shows nothing in the other months.
- On tests with 2025 and 2026 (with real weather) the average error was about 28 MW for tomorrow (about 55 MW on the
  highest-use days, the top 10% of load days) and about 37 MW for days 2 to 7 (about 69 MW on the highest-use days).
  With forecast weather the errors are larger, and the model is usually too low on the highest-use days.
- Vulnerability shows who may have a harder time. It is **not** a count of sick people.
- Seven tracts with no median income are not scored (about 4,400 people).
""")

st.caption("Data: NYISO load, Open-Meteo weather, US Census ACS (2024). Code and method are public.")