# Bikeshare Demand and Weather: NYC vs. Los Angeles

How does bikeshare demand move with the weather, once you account for time and place? And does the answer change between two very different cities?

I built hourly panels from about 35 million Citi Bike and LA Metro Bike Share trips, joined them to hourly weather, and fit count models with region, month and hour fixed effects.

## Results

Estimated change in hourly trips, holding region, month, hour and the other variables fixed (95% CI):

| | New York City | Los Angeles |
|---|---|---|
| **Each extra 1 °C** | **+2.5%** (2.0 to 3.0) | **−1.2%** (−1.6 to −0.7) |
| **Each extra 1 mm of rain in the hour** | **−10.6%** (−13.8 to −7.3) | **−28.1%** (−40.4 to −13.3) |
| **Weekend** | −2.0% (−6.6 to 2.8), not distinguishable from zero | +8.2% (4.8 to 11.7) |

- **Temperature goes in opposite directions.** Warmer hours have more trips in NYC and slightly fewer in LA.
- **Rain reduces trips in both cities.** LA's estimate is larger but much less certain, because it rarely rains there.
- **Snow** is strongly negative in NYC (−56% per mm of water equivalent, CI −70 to −37). LA had none in this period.

These are associations, not causal effects.

![Average hourly trips by region, NYC](plots/assembly/NYC_hourly_trips_by_region.png)

## Data

| | New York City | Los Angeles |
|---|---|---|
| Source | [Citi Bike](https://citibikenyc.com/system-data) | [Metro Bike Share](https://bikeshare.metro.net/about/data/) |
| Period | 2023 | July 2024 to September 2025 |
| Trips after cleaning | 34.5 million | 539 thousand |
| Regions | South, Middle, North, East | Downtown LA, Westside, North Hollywood |
| Panel rows (region × date × hour) | 35,036 | 32,901 |

Weather comes from the [Open-Meteo archive API](https://open-meteo.com/en/docs/historical-weather-api), using one central point per region.

**Cleaning**

- Dropped trips with missing timestamps or locations, and trips over 10 hours.
- Dropped trips under 15 minutes that started and ended at the same station, since those are mostly people putting a bike straight back.
- Kept hours with zero trips by joining trips onto the full weather grid. Otherwise the model would only see hours when someone rode.
- Read the Citi Bike files (about 10 GB) in chunks and aggregated them to hourly counts as they loaded.

## Model

```
trips ~ temperature + rain + snow (NYC only) + weekend + region + month + hour
```

- **Negative binomial (NB2).** I fit a Poisson model first, but trip counts vary far more than Poisson allows, especially in NYC (Pearson dispersion of 128.6, vs. 3.0 in LA).
- **Standard errors clustered by day**, because hours within the same day aren't independent.
- **Is temperature worth including?** I wasn't sure it would add anything once hour and month were in the model, so I compared versions with and without it. Including it fit better in both cities (ΔAIC of −1,287 in NYC and −137 in LA).

![Predicted vs. actual hourly trips, NYC](plots/GLM/NYC_predicted_vs_actual_hourly_NB2.png)

The NYC model tends to underpredict the busiest hours.

## What I learned

**1. Different types of models**

I was initially using an Ordinary Least Squares (OLS) model on the panel. When plotting predicted versus actual values, I saw that the model produced negative predicted trip counts, which prompted me to notice other issues with OLS. I learned OLS assumes continuous outcomes and constant variance, while hourly trip counts are discrete, non-negative, and very variable. That led me to switch to count models designed for this setting.

**2. Refining the model**

An early version included e-bike usage as a covariate. This fed rider behavior back into the model and blurred the interpretation of weather effects. Removing it refocused the model on how demand varies with outside conditions.

**3. Scaling up**

Moving from LA to NYC meant rebuilding the pipeline around hourly aggregation to handle tens of millions of trips while keeping the modeling inputs consistent.

## Limitations

- **The last day of each panel is wrong.** The date filter leaves out trips on the final day (December 31, 2023 in NYC; September 30, 2025 in LA), so those hours show up as zeros. Refitting without them barely changes the weather estimates: temperature goes from +2.5% to +2.4% in NYC and stays at −1.2% in LA.
- **NYC regions are rough latitude/longitude boxes**, not boroughs. "East," for example, covers Queens but also part of Brooklyn.
- **One weather point per region** misses local differences.
- **Temperature is linear in the model**, so it can't show demand dropping off on very hot days.
- **The two cities cover different periods**, so some of the gap between them could come from timing.
- **Model comparisons are in-sample.** I don't make forecasting claims.

## Running it

The processed panels are included, so you can rerun the models without downloading anything. Run these from the top folder:

```bash
pip install numpy pandas matplotlib statsmodels patsy
python model/hourly_GLM_model.py
python model/GLM_model_with_vs_without_temperature.py
```

Both default to NYC. To run LA, switch the city and file paths at the top of each script.

To rebuild the panels:

1. Set the dates in `assembly/constants.py`.
2. Run `acquire_weather_data.py` once per region (also needs `openmeteo-requests`, `requests-cache` and `retry-requests`).
3. For LA, run `LA_clean_metro_trips.py`, then `LA_assemble_panels.py`.
4. For NYC, put the monthly Citi Bike CSVs in `data/raw/NYC/`, then run `NYC_assemble_panels.py`. The raw files aren't in the repo because of their size.

## Folders

```
assembly/   get weather, clean trips, build the hourly panels
model/      count models, temperature comparison, old OLS model
data/       LA raw trips, weather, final panels for both cities
results/    regression summaries and effect tables
plots/      charts of the data and model fit
```
