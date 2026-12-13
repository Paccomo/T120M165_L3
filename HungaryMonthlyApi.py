import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from AirPollutionIndex import calculate_daily_api


MONTHS = (
    "Sausis",
    "Vasaris",
    "Kovas",
    "Balandis",
    "Gegužė",
    "Birželis",
    "Liepa",
    "Rugpjūtis",
    "Rugsėjis",
    "Spalis",
    "Lapkritis",
    "Gruodis",
)
SHORT_MONTHS = ("Sau", "Vas", "Kov", "Bal", "Geg", "Bir", "Lie", "Rgp", "Rgs", "Spa", "Lap", "Gru")
CONSOLE_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def summarize_monthly_api(observations, cities=None):
    """Average the selected cities' daily API for each date, then summarize it by month."""
    if cities is not None:
        observations = observations.loc[observations["City"].isin(cities)]
    city_days = calculate_daily_api(observations).dropna(subset=["API"])
    dates = pd.to_datetime(city_days["Date"])
    country_daily = city_days["API"].groupby(dates).mean().sort_index()
    cities_per_day = city_days["City"].groupby(dates).nunique()

    by_month = (
        country_daily.groupby(country_daily.index.month)
        .agg(MeanAPI="mean", MedianAPI="median", Days="size")
        .reindex(range(1, 13))
    )
    by_month["Days"] = by_month["Days"].fillna(0).astype(int)
    by_month = by_month.rename_axis("Month")

    year_month = (
        country_daily.groupby([country_daily.index.year, country_daily.index.month])
        .mean()
        .unstack()
        .reindex(columns=range(1, 13))
        .rename_axis(index="Year", columns="Month")
    )
    return country_daily, cities_per_day, by_month, year_month


def _area_label(observations, cities):
    all_cities = observations["City"].dropna().unique()
    if cities is None or set(all_cities) <= set(cities):
        return "Vengrijoje", "Hungary"
    names = ", ".join(sorted(cities))
    return f"({names})", names


def plot_monthly_api(observations, *, cities=None):
    """Print and plot which calendar months have the highest API in the selected cities."""
    country_daily, cities_per_day, by_month, year_month = summarize_monthly_api(observations, cities)
    area, console_area = _area_label(observations, cities)
    if country_daily.empty:
        print(f"\nNo daily API observations for {console_area}.")
        return None

    print(
        f"\n{console_area} mean daily API by month, {country_daily.index.min():%Y-%m-%d} - "
        f"{country_daily.index.max():%Y-%m-%d} "
        f"({cities_per_day.min()}-{cities_per_day.max()} cities per day)"
    )
    print(by_month.rename(index=dict(zip(range(1, 13), CONSOLE_MONTHS))).to_string(
        float_format="{:.2f}".format, na_rep="n/a"
    ))
    top_months = year_month.stack().nlargest(5)
    print("\nFive year-months with the highest mean API")
    for (year, month), value in top_months.items():
        print(f"  {year}-{month:02d}  {value:.2f}")

    means = by_month["MeanAPI"]
    highest = means.eq(means.max())
    colors = highest.map({True: "#B44923", False: "#416985"})

    figure, (bar_axis, heat_axis) = plt.subplots(
        1, 2, figsize=(15, 5.4), layout="constrained", width_ratios=(1, 1.25)
    )
    bars = bar_axis.bar(range(12), means.fillna(0), color=colors, width=0.7)
    bar_axis.bar_label(
        bars, labels=[f"{value:.0f}" if pd.notna(value) else "" for value in means], padding=3, fontsize=9
    )
    bar_axis.set_xticks(range(12), SHORT_MONTHS)
    for tick, is_highest in zip(bar_axis.get_xticklabels(), highest):
        if is_highest:
            tick.set(color="#B44923", fontweight="bold")
    bar_axis.set_ylabel("Vidutinis dienos API")
    bar_axis.set_title("Vidurkis pagal mėnesį (visi metai)", loc="left")
    bar_axis.set_axisbelow(True)
    bar_axis.grid(axis="y", alpha=0.25)
    bar_axis.spines[["top", "right"]].set_visible(False)

    image = heat_axis.imshow(np.ma.masked_invalid(year_month.to_numpy(dtype=float)), aspect="auto", cmap="YlOrRd")
    heat_axis.set_xticks(range(12), SHORT_MONTHS)
    heat_axis.set_yticks(range(len(year_month)), year_month.index)
    for row, year in enumerate(year_month.index):
        for column, value in enumerate(year_month.loc[year]):
            if pd.notna(value):
                heat_axis.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=8)
    heat_axis.set_title("Vidurkis pagal metus ir mėnesį", loc="left")
    figure.colorbar(image, ax=heat_axis, label="Vidutinis dienos API")
    figure.suptitle(f"Kuriais mėnesiais API {area} didžiausias?", x=0.01, ha="left", weight="bold")
    figure.supxlabel(
        "Dienos API – pasirinktų miestų dienos API vidurkis; miesto API = MAX(PM10, PM2.5, NO2, O3, SO2, CO)",
        fontsize=9,
    )
    return figure


def plot_hungary_monthly_api(observations):
    return plot_monthly_api(observations)
