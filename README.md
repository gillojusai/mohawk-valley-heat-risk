# Heat, Power and People at Risk: Mohawk Valley (Oneida, Herkimer, Otsego)

This is the web page of my DSA 598 Capstone project at SUNY Polytechnic Institute.
It forecasts the next seven days of electricity stress in the Mohawk Valley and shows which census tracts
would be hit hardest by heat.

**Risk = demand stress x vulnerability**

- **Demand stress** (0 to 1): how high the forecast peak load is, compared with the summer peaks of 2018 to 2024.
- **Vulnerability** (0 to 1): how hard heat can hit the people of a census tract (8 Census indicators).

The tool is made for hot days (May to September). In the other months the live forecast is switched off,
and the page shows a replay of a past summer date so you can see how it works.

## Data (public only)

| What | Source |
|---|---|
| Electricity load, zone MHK VL | NYISO public data |
| Weather and past weather forecasts | Open-Meteo (no key needed) |
| Vulnerability indicators | US Census ACS 5-year, 2024 |

No key or password is used by this page.

## Files

```
app.py                  the page (Streamlit)
core.py                 the forecast and risk logic
requirements.txt        packages
final_files/            made by the notebook (cells 47 and 50)
    final_nextday_model.json    model for tomorrow
    final_weather_model.json    model for days 2 to 7
    all_peaks.npy               summer peaks 2018 to 2024, turns MW into stress
    settings.json               features, cut points, correction rules
    vulnerability_tracts.csv    tract scores
    county_table.csv            county scores
    daily_peak_load.csv         daily peak load history
```

## Run it on your computer

```
pip install -r requirements.txt
streamlit run app.py
```

## Put it online (Streamlit Community Cloud)

1. Push this folder to a GitHub repository.
2. Go to share.streamlit.io and sign in with GitHub.
3. Choose New app, pick the repository and the branch, set the main file to `app.py`, then Deploy.

## Limits

- The load is for the whole Mohawk Valley zone. Each county uses the weather of one point (Utica, Herkimer village, Cooperstown). The model learned from the Utica weather, so the stress of Herkimer and Otsego is an estimate.
- The models are trained on May to September 2018 to 2026 only.
- Days 5 to 7 are an outlook, not a firm warning.
- Vulnerability shows who may have a harder time. It is not a count of sick people.
- Seven census tracts with no median income are not scored.

Author: Sai Praneeth Gilloju. Mentor: Dr. Nicolau DePaula. Instructor: Dr. William Thistleton.
