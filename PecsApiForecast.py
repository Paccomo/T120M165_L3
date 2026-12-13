"""Forecast daily API for a Hungarian city using Prophet 1.4.0."""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from AirPollutionIndex import calculate_daily_api


def _keep_prophet_plot_log(record):
    return record.getMessage() != "Importing plotly failed. Interactive plots will not work."


# The dashboard renders Matplotlib figures, so Prophet's optional Plotly notice is irrelevant.
_prophet_plot_logger = logging.getLogger("prophet.plot")
_prophet_plot_logger.addFilter(_keep_prophet_plot_log)
try:
    from prophet import Prophet
finally:
    _prophet_plot_logger.removeFilter(_keep_prophet_plot_log)


PECS_CITY = "Pécs"
TARGET_DATE = pd.Timestamp("2027-06-01")
HORIZON = pd.Timedelta(days=171)
FORECAST_CUTOFF = TARGET_DATE - HORIZON
BACKTEST_YEARS = range(2022, TARGET_DATE.year)
WEATHER = ("temperature", "humidity")


def prepare_city_daily_data(observations, *, city):
    city_rows = observations.loc[
        observations["Country"].eq("HU")
        & observations["City"].eq(city)
        & observations["Date"].le(FORECAST_CUTOFF.date().isoformat())
    ]
    api = calculate_daily_api(city_rows)[["Date", "API"]].rename(columns={"Date": "ds", "API": "y"})

    weather_rows = city_rows.loc[city_rows["Specie"].isin(WEATHER)]
    weather_values = pd.to_numeric(weather_rows["Value"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    weather = (
        weather_rows.assign(Value=weather_values)
        .pivot_table(index="Date", columns="Specie", values="Value", aggfunc="mean")
        .reindex(columns=WEATHER)
        .rename_axis(index="ds", columns=None)
        .reset_index()
    )
    daily = api.merge(weather, on="ds", how="left", validate="one_to_one")
    return daily.assign(ds=pd.to_datetime(daily["ds"])).sort_values("ds", ignore_index=True)


def prepare_pecs_daily_data(observations):
    return prepare_city_daily_data(observations, city=PECS_CITY)


def fit_api_prophet(training, *, uncertainty_samples=0):
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        interval_width=0.8,
        uncertainty_samples=uncertainty_samples,
    )
    for regressor in WEATHER:
        model.add_regressor(
            regressor,
            regressor_predictor={
                "yearly_seasonality": True,
                "weekly_seasonality": False,
                "daily_seasonality": False,
                "uncertainty_samples": uncertainty_samples,
            },
        )
    return model.fit(training[["ds", "y", *WEATHER]])


def backtest_api_forecast(daily):
    """Refit the weather-assisted API model at each historical cutoff and score its forecast."""
    training_days = daily.dropna(subset=["y", *WEATHER])
    observed_api = daily.dropna(subset=["y"]).set_index("ds")["y"]
    results = []
    skipped = []
    for year in BACKTEST_YEARS:
        endpoint = pd.Timestamp(year, 6, 1)
        cutoff = endpoint - HORIZON
        forecast_dates = pd.date_range(cutoff, endpoint, inclusive="right")
        actual = observed_api.loc[observed_api.index.isin(forecast_dates)]
        training = training_days.loc[training_days["ds"].le(cutoff)]
        if actual.empty or len(training) < 2:
            skipped.append(endpoint.date().isoformat())
            continue

        # A dates-only prediction frame keeps observed holdout weather out of the forecasts.
        future = pd.DataFrame({"ds": forecast_dates})
        model = fit_api_prophet(training)
        forecast = model.predict(future).set_index("ds")["yhat"].clip(lower=0)
        fold_scores = actual.to_frame().join(forecast)
        fold_scores["Endpoint"] = endpoint
        results.append(fold_scores.reset_index())

    scores = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    return scores, skipped


backtest_pecs_api = backtest_api_forecast


def summarize_backtests(scores):
    errors = scores["yhat"] - scores["y"]
    endpoint = scores["ds"].eq(scores["Endpoint"])
    measurements = {
        "Days": len(errors),
        "MAE": errors.abs().mean(),
        "RMSE": np.sqrt(errors.pow(2).mean()),
        "1 June MAE": errors.loc[endpoint].abs().mean(),
    }
    return pd.DataFrame([measurements])


def plot_city_api_forecast(observations, *, city):
    daily = prepare_city_daily_data(observations, city=city)
    training = daily.dropna(subset=["y", *WEATHER])
    if len(training) < 2:
        print(f"\nInsufficient {city} observations with API, temperature, and humidity to fit Prophet.")
        return

    print(f"\n{city} API forecast for {TARGET_DATE:%Y-%m-%d} from {FORECAST_CUTOFF:%Y-%m-%d}")
    print(f"Training on {len(training):,} days with API and both weather variables.")
    forecast_dates = pd.date_range(FORECAST_CUTOFF, TARGET_DATE, inclusive="right")
    model = fit_api_prophet(training, uncertainty_samples=1000)
    forecast = model.predict(pd.DataFrame({"ds": forecast_dates})).set_index("ds")
    # API's lower bound is zero, including the reported prediction interval.
    forecast = forecast[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0)
    target = forecast.loc[TARGET_DATE]
    print(
        f"Predicted API: {target['yhat']:.1f} (80% prediction interval "
        f"{target['yhat_lower']:.1f} to {target['yhat_upper']:.1f})"
    )

    scores, skipped = backtest_api_forecast(daily)
    if skipped:
        print("Unscored backtest endpoints:", ", ".join(skipped))
    if not scores.empty:
        print(f"\n{HORIZON.days}-day ex-ante backtest for {city}")
        print(summarize_backtests(scores).to_string(index=False, float_format="{:.2f}".format))
        june_scores = scores.loc[scores["ds"].eq(scores["Endpoint"]), ["ds", "y", "yhat"]]
        print("\nForecasts for historical 1 June dates")
        print(june_scores.rename(columns={"ds": "Date", "y": "Actual", "yhat": "Predicted"}).to_string(
            index=False, float_format="{:.2f}".format
        ))

    history = daily.set_index("ds")["y"].asfreq("D").loc[FORECAST_CUTOFF - pd.Timedelta(days=365):]
    figure, axis = plt.subplots(figsize=(11, 5), layout="constrained")
    axis.plot(history.index, history, color="#416985", linewidth=1, label="Stebėtas API")
    axis.plot(forecast.index, forecast["yhat"], color="#B44923", label="Prognozuotas API")
    axis.fill_between(
        forecast.index, forecast["yhat_lower"], forecast["yhat_upper"],
        color="#B44923", alpha=0.16, label="80 % prognozės intervalas",
    )
    axis.axvline(FORECAST_CUTOFF, color="#647887", linestyle="--", linewidth=1)
    axis.scatter(TARGET_DATE, target["yhat"], color="#B44923", zorder=3)
    axis.annotate(
        f"{target['yhat']:.1f}".replace(".", ","),
        (TARGET_DATE, target["yhat"]),
        xytext=(8, 8),
        textcoords="offset points",
        color="#B44923",
        weight="bold",
    )
    axis.set(title=f"{city} API prognozė iki {TARGET_DATE:%Y-%m-%d}", xlabel="Data", ylabel="Dienos API")
    axis.set_ylim(bottom=0)
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    return figure


def plot_pecs_api_forecast(observations):
    return plot_city_api_forecast(observations, city=PECS_CITY)
