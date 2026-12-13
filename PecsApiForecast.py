"""Forecast daily API for a Hungarian city using Prophet 1.4.0."""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import seaborn.objects as so
from matplotlib.patches import Patch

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
PLOT_START = pd.Timestamp("2023-12-01")
WEATHER = ("temperature", "humidity")
REGRESSOR_COMPONENT = "extra_regressors_additive"
OBSERVED_COLOR = "#416985"
FORECAST_COLOR = "#B44923"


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
            mode="additive",
            regressor_predictor={
                "yearly_seasonality": True,
                "weekly_seasonality": False,
                "daily_seasonality": False,
                "uncertainty_samples": uncertainty_samples,
            },
        )
    return model.fit(training[["ds", "y", *WEATHER]])


def backtest_api_forecast(daily, *, include_unobserved=False):
    """Return historical forecasts, optionally including days without a matching observation."""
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
        fold = actual.to_frame().join(forecast, how="right" if include_unobserved else "left")
        fold["Endpoint"] = endpoint
        results.append(fold.reset_index())

    forecasts = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    return forecasts, skipped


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


def _plot_extra_regressors(model, training, future_effect, *, city, date_limits):
    figure, axis = plt.subplots(figsize=(14, 3.8), layout="constrained")
    history_weather = training.loc[training["ds"].ge(PLOT_START), ["ds", *WEATHER]]
    if not history_weather.empty:
        # The future interval has already been calculated. Only compute the historical point estimates.
        model.uncertainty_samples = 0
        history_effect = model.predict(history_weather).set_index("ds")[REGRESSOR_COMPONENT].asfreq("D")
        sns.lineplot(
            x=history_effect.index, y=history_effect, units=history_effect.isna().cumsum(),
            estimator=None, errorbar=None, color=OBSERVED_COLOR, linewidth=1,
            label="Pagal stebėtus orų duomenis", ax=axis,
        )
    sns.lineplot(
        x=future_effect.index, y=future_effect, estimator=None, errorbar=None,
        color=FORECAST_COLOR, label="Pagal prognozuotus orų duomenis", ax=axis,
    )
    axis.axhline(0, color="#647887", linewidth=1)
    axis.axvline(FORECAST_CUTOFF, color="#647887", linestyle="--", linewidth=1)
    axis.set(
        title=f"{city} · Papildomų regresorių indėlis (extra regressors additive)",
        xlabel="Data",
        ylabel="Indėlis į prognozę",
        xlim=date_limits,
    )
    # Gaps in the observed weather can yield multiple line segments with the same label.
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(
        handles=list(dict(zip(labels, handles)).values()),
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2, frameon=False,
    )
    axis.grid(axis="y", alpha=0.25)
    sns.despine(ax=axis)
    return figure


def plot_city_api_forecast(observations, *, city, include_dashboard_outputs=False):
    """Return the forecast figure, with the regressor figure and scores for the dashboard."""
    daily = prepare_city_daily_data(observations, city=city)
    training = daily.dropna(subset=["y", *WEATHER])
    if len(training) < 2:
        print(f"\nInsufficient {city} observations with API, temperature, and humidity to fit Prophet.")
        return

    print(f"\n{city} API forecast for {TARGET_DATE:%Y-%m-%d} from {FORECAST_CUTOFF:%Y-%m-%d}")
    print(f"Training on {len(training):,} days with API and both weather variables.")
    forecast_dates = pd.date_range(FORECAST_CUTOFF, TARGET_DATE, inclusive="right")
    model = fit_api_prophet(training, uncertainty_samples=1000)
    prediction = model.predict(pd.DataFrame({"ds": forecast_dates})).set_index("ds")
    # API's lower bound is zero, including the reported prediction interval.
    forecast = prediction[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0)
    target = forecast.loc[TARGET_DATE]
    print(
        f"Predicted API: {target['yhat']:.1f} (80% prediction interval "
        f"{target['yhat_lower']:.1f} to {target['yhat_upper']:.1f})"
    )

    backtests, skipped = backtest_api_forecast(daily, include_unobserved=True)
    summary = None
    if skipped:
        print("Unscored backtest endpoints:", ", ".join(skipped))
    if not backtests.empty:
        scores = backtests.dropna(subset=["y"])
        summary = summarize_backtests(scores)
        print(f"\n{HORIZON.days}-day ex-ante backtest for {city}")
        print(summary.to_string(index=False, float_format="{:.2f}".format))
        june_scores = scores.loc[scores["ds"].eq(scores["Endpoint"]), ["ds", "y", "yhat"]]
        print("\nForecasts for historical 1 June dates")
        print(june_scores.rename(columns={"ds": "Date", "y": "Actual", "yhat": "Predicted"}).to_string(
            index=False, float_format="{:.2f}".format
        ))
        backtests = backtests.loc[backtests["ds"].ge(PLOT_START)]

    history = daily.set_index("ds")["y"].asfreq("D").loc[PLOT_START:]

    interval_alpha = 0.16
    figure, axis = plt.subplots(figsize=(14, 5.5), layout="constrained")
    (
        so.Plot(forecast.reset_index(), x="ds", ymin="yhat_lower", ymax="yhat_upper")
        .add(so.Band(color=FORECAST_COLOR, alpha=interval_alpha))
        .on(axis)
        .plot()
    )
    # Preserve missing days as gaps when Seaborn drops missing values.
    sns.lineplot(
        x=history.index, y=history, units=history.isna().cumsum(),
        estimator=None, errorbar=None, color=OBSERVED_COLOR, linewidth=1, label="Stebėtas API", ax=axis,
    )
    if not backtests.empty:
        sns.lineplot(
            data=backtests, x="ds", y="yhat", units="Endpoint",
            estimator=None, errorbar=None, color="#B91C1C", linewidth=1.5, linestyle="--",
            label="Istorinė prognozė", ax=axis,
        )
    sns.lineplot(
        x=forecast.index, y=forecast["yhat"], estimator=None, errorbar=None,
        color=FORECAST_COLOR, label="Ateities API prognozė", ax=axis,
    )
    axis.axvline(FORECAST_CUTOFF, color="#647887", linestyle="--", linewidth=1)
    sns.scatterplot(x=[TARGET_DATE], y=[target["yhat"]], color=FORECAST_COLOR, s=36, edgecolor="none", zorder=3, ax=axis)
    axis.annotate(
        f"{target['yhat']:.1f}".replace(".", ","),
        (TARGET_DATE, target["yhat"]),
        xytext=(8, 8),
        textcoords="offset points",
        color=FORECAST_COLOR,
        weight="bold",
    )
    axis.set(title=f"{city} API prognozė iki {TARGET_DATE:%Y-%m-%d}", xlabel="Data", ylabel="Dienos API")
    axis.set_xlim(left=PLOT_START)
    axis.set_ylim(bottom=0)
    handles, labels = axis.get_legend_handles_labels()
    series_handles = dict(zip(labels, handles))
    interval_handle = Patch(facecolor=FORECAST_COLOR, alpha=interval_alpha, label="80 % ateities prognozės intervalas")
    axis.legend(
        handles=[*series_handles.values(), interval_handle],
        loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False,
    )
    axis.grid(axis="y", alpha=0.25)
    sns.despine(ax=axis)
    if include_dashboard_outputs:
        regressor_figure = _plot_extra_regressors(
            model, training, prediction[REGRESSOR_COMPONENT], city=city, date_limits=axis.get_xlim()
        )
        return figure, regressor_figure, summary
    return figure


def plot_pecs_api_forecast(observations):
    return plot_city_api_forecast(observations, city=PECS_CITY)
