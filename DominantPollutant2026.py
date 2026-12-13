import matplotlib.pyplot as plt
import pandas as pd

from AirPollutionIndex import API_POLLUTANTS, calculate_daily_api


YEAR = 2026
POLLUTANT_LABELS = {
    "pm25": "PM2.5",
    "o3": "O3",
    "pm10": "PM10",
    "no2": "NO2",
    "so2": "SO2",
    "co": "CO",
}
POLLUTANT_COLORS = {
    "pm25": "#B44923",
    "o3": "#416985",
    "pm10": "#D9A441",
    "no2": "#7A8C5A",
    "so2": "#8E6C8A",
    "co": "#647887",
}
MONTHS = ("Sau", "Vas", "Kov", "Bal", "Geg", "Bir", "Lie", "Rgp", "Rgs", "Spa", "Lap", "Gru")


def daily_dominant_pollutants(observations, *, year, cities=None):
    """For each city-day in the year, name the pollutant whose sub-index equals the API."""
    year_rows = observations.loc[
        observations["Date"].between(f"{year:04d}-01-01", f"{year + 1:04d}-01-01", inclusive="left")
    ]
    if cities is not None:
        year_rows = year_rows.loc[year_rows["City"].isin(cities)]
    daily_api = calculate_daily_api(year_rows).dropna(subset=["API"])
    pollutant_values = daily_api[list(API_POLLUTANTS)]
    # On a tie idxmax keeps the first pollutant in API_POLLUTANTS order; ties are counted separately.
    return daily_api.assign(
        Dominant=pollutant_values.idxmax(axis=1),
        Tied=pollutant_values.eq(daily_api["API"], axis=0).sum(axis=1).gt(1),
    )


def summarize_dominant_pollutants(observations, *, year, cities=None):
    days = daily_dominant_pollutants(observations, year=year, cities=cities)
    counts = pd.crosstab(days["City"], days["Dominant"])
    order = [pollutant for pollutant in API_POLLUTANTS if pollutant in counts.columns]
    order.sort(key=lambda pollutant: counts[pollutant].sum(), reverse=True)
    counts = counts[order]
    shares = counts.div(counts.sum(axis=1), axis=0).mul(100)

    summary = shares.round(1).rename(columns=POLLUTANT_LABELS)
    summary["MostOften"] = counts.idxmax(axis=1).map(POLLUTANT_LABELS)
    summary["Days"] = counts.sum(axis=1)
    summary["TiedDays"] = days.groupby("City")["Tied"].sum()
    first = order[0]
    summary = summary.loc[shares[first].sort_values(ascending=False).index]
    return days, counts.loc[summary.index], shares.loc[summary.index], summary


def plot_dominant_pollutants_by_year(observations, *, year, cities=None):
    """Print and plot which pollutant most often set the daily API in each city during a year."""
    days, counts, shares, summary = summarize_dominant_pollutants(observations, year=year, cities=cities)
    if days.empty:
        print(f"\nNo daily API observations in {year}.")
        return None

    dates = pd.to_datetime(days["Date"])
    print(f"\nDominant API pollutant by city in {year} (% of days, through {dates.max():%Y-%m-%d})")
    print(summary.to_string())

    monthly = pd.crosstab(dates.dt.month, days["Dominant"], normalize="index").mul(100)
    monthly = monthly.reindex(columns=shares.columns, fill_value=0)

    figure, (city_axis, month_axis) = plt.subplots(
        1, 2, figsize=(15, 5.6), layout="constrained", width_ratios=(1.25, 1)
    )
    left = pd.Series(0.0, index=shares.index)
    for pollutant in shares.columns:
        values = shares[pollutant]
        bars = city_axis.barh(
            shares.index, values, left=left, color=POLLUTANT_COLORS[pollutant],
            height=0.65, label=POLLUTANT_LABELS[pollutant],
        )
        city_axis.bar_label(
            bars, labels=[f"{value:.0f} %" if value >= 6 else "" for value in values],
            label_type="center", color="white", fontsize=9, weight="bold",
        )
        left += values
    city_axis.invert_yaxis()
    city_axis.set_xlim(0, 100)
    city_axis.set_xlabel("Dienų dalis, %")
    city_axis.set_yticks(range(len(shares)), [f"{city}  ({counts.loc[city].sum()} d.)" for city in shares.index])
    city_axis.set_title("Kuris teršalas lėmė dienos API, pagal miestą", loc="left")
    city_axis.tick_params(axis="y", length=0)
    city_axis.spines[["top", "right", "left"]].set_visible(False)

    bottom = pd.Series(0.0, index=monthly.index)
    for pollutant in monthly.columns:
        month_axis.bar(
            [MONTHS[month - 1] for month in monthly.index], monthly[pollutant], bottom=bottom,
            color=POLLUTANT_COLORS[pollutant], width=0.75,
        )
        bottom += monthly[pollutant]
    month_axis.set_ylim(0, 100)
    month_axis.set_ylabel("Dienų dalis, % (pasirinkti miestai)")
    month_axis.set_title("Pagal mėnesį", loc="left")
    month_axis.spines[["top", "right"]].set_visible(False)

    figure.legend(
        *city_axis.get_legend_handles_labels(), loc="outside upper right", ncols=len(shares.columns), frameon=False
    )
    figure.suptitle(
        f"Kuris teršalas {year} m. dažniausiai nulėmė dienos API Vengrijos miestuose?",
        x=0.01, ha="left", weight="bold",
    )
    tied = int(days["Tied"].sum())
    figure.supxlabel(
        f"Duomenys iki {dates.max():%Y-%m-%d}; API = MAX(PM10, PM2.5, NO2, O3, SO2, CO); "
        f"dienų su lygiais maksimumais: {tied}",
        fontsize=9,
    )
    return figure


def plot_dominant_pollutants(observations):
    return plot_dominant_pollutants_by_year(observations, year=YEAR)
