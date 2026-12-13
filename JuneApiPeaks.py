from calendar import monthrange
from datetime import date, timedelta

import matplotlib.pyplot as plt
import seaborn as sns

from AirPollutionIndex import API_POLLUTANTS, calculate_daily_api


JUNE_YEAR = 2026
JUNE_MONTH = 6


def summarize_monthly_api_peaks(observations, *, year, month, cities=None):
    """Find each selected city's peak observed daily API and its coverage for the month."""
    if cities is not None:
        observations = observations.loc[observations["City"].isin(cities)]
    city_names = observations["City"].dropna().unique()
    month_start = date(year, month, 1)
    next_month = month_start + timedelta(days=monthrange(year, month)[1])
    in_month = observations["Date"].between(month_start.isoformat(), next_month.isoformat(), inclusive="left")
    observed_days = calculate_daily_api(observations.loc[in_month]).dropna(subset=["API"])
    complete_days = observed_days.loc[observed_days["PollutantsAvailable"].eq(len(API_POLLUTANTS))]

    peaks = (
        observed_days.sort_values(["API", "Date"], ascending=[False, True])
        .drop_duplicates("City")
        .set_index("City")[["API", "Date", "PollutantsAvailable"]]
        .rename(columns={"API": "PeakAPI", "Date": "PeakDate", "PollutantsAvailable": "PeakPollutants"})
        .reindex(city_names)
    )
    peaks["PeakPollutants"] = peaks["PeakPollutants"].astype("Int64")
    peaks["ObservedDays"] = observed_days.groupby("City").size().reindex(peaks.index, fill_value=0)
    peaks["CompleteDays"] = complete_days.groupby("City").size().reindex(peaks.index, fill_value=0)
    return peaks.sort_values(["PeakAPI", "City"], ascending=[False, True]).reset_index()


def summarize_june_api_peaks(observations):
    return summarize_monthly_api_peaks(observations, year=JUNE_YEAR, month=JUNE_MONTH)


def plot_monthly_api_peaks(observations, *, year, month, cities=None):
    summary = summarize_monthly_api_peaks(observations, year=year, month=month, cities=cities)
    period = f"{year:04d}-{month:02d}"
    print(f"\nPeak daily API by city in {period}")
    print(summary.to_string(index=False, na_rep="n/a"))

    ranked = summary.dropna(subset=["PeakAPI"])
    missing_cities = summary.loc[summary["ObservedDays"].eq(0), "City"]
    if not missing_cities.empty:
        print(f"Cities without a daily API in {period}:", ", ".join(missing_cities))
    if ranked.empty:
        return

    highest_api = ranked["PeakAPI"].max()
    colors = ranked["PeakAPI"].eq(highest_api).map({True: "#B44923", False: "#416985"})
    city_order = ranked["City"].tolist()

    figure, axis = plt.subplots(figsize=(11, 0.53 * len(ranked) + 1.8), layout="constrained")
    sns.barplot(
        data=ranked,
        x="PeakAPI",
        y="City",
        order=city_order,
        hue="City",
        hue_order=city_order,
        palette=dict(zip(city_order, colors)),
        dodge=False,
        width=0.65,
        saturation=1,
        errorbar=None,
        legend=False,
        ax=axis,
    )
    for position, row in enumerate(ranked.itertuples(index=False)):
        label = f"{row.PeakAPI:g}  ·  {row.PeakDate}"
        axis.annotate(label, (row.PeakAPI, position), xytext=(6, 0), textcoords="offset points", va="center")

    axis.set_title(f"Didžiausias dienos API Vengrijos miestuose ({period})", loc="left", weight="bold")
    axis.set_xlabel("Didžiausias dienos API")
    axis.set_ylabel("")
    axis.set_xlim(0, max(highest_api, 1) * 1.42)
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=0.25)
    sns.despine(ax=axis, left=True)
    axis.tick_params(axis="y", length=0)
    if not missing_cities.empty:
        figure.supxlabel(f"Dienos API neapskaičiuotas miestuose – {', '.join(missing_cities)}", fontsize=9)
    return figure


def plot_june_api_peaks(observations):
    return plot_monthly_api_peaks(observations, year=JUNE_YEAR, month=JUNE_MONTH)
