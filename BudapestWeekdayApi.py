import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from AirPollutionIndex import calculate_daily_api


BUDAPEST_CITY = "Budapest"
YEAR = 2026
WEEKDAYS = (
    "Pirmadienis",
    "Antradienis",
    "Trečiadienis",
    "Ketvirtadienis",
    "Penktadienis",
    "Šeštadienis",
    "Sekmadienis",
)


def plot_weekday_api(observations, *, city, year):
    """Print weekday API means and plot the daily distributions for a city and year."""
    city_rows = observations.loc[
        observations["City"].eq(city)
        & observations["Date"].between(f"{year:04d}-01-01", f"{year + 1:04d}-01-01", inclusive="left")
    ]
    daily_api = calculate_daily_api(city_rows).dropna(subset=["API"])
    if daily_api.empty:
        print(f"\nNo daily API observations for {city} in {year}.")
        return

    dates = pd.to_datetime(daily_api["Date"])
    weekdays = dates.dt.day_of_week
    api = daily_api["API"]
    summary = api.groupby(weekdays).agg(MeanAPI="mean", Days="size").reindex(range(len(WEEKDAYS)))
    summary["Days"] = summary["Days"].fillna(0).astype(int)
    summary = summary.rename_axis("Weekday")
    print(f"\n{city} daily API by weekday in {year} (through {dates.max():%Y-%m-%d})")
    labeled_summary = summary.rename(index=dict(enumerate(WEEKDAYS)))
    print(labeled_summary.to_string(float_format="{:.2f}".format, na_rep="n/a"))

    means = summary["MeanAPI"].dropna()
    highest = means.eq(means.max())
    mean_palette = {True: "#B44923", False: "#235C76"}
    median_color = "#354859"

    figure, axis = plt.subplots(figsize=(11, 5.2), layout="constrained")
    sns.boxplot(
        x=weekdays,
        y=api,
        order=range(len(WEEKDAYS)),
        width=0.5,
        color="#DAE6EE",
        saturation=1,
        linecolor="#416985",
        linewidth=1,
        medianprops={"color": median_color, "linewidth": 1.6},
        flierprops={"marker": "o", "markersize": 4, "markeredgecolor": "#647887"},
        ax=axis,
    )
    sns.scatterplot(
        x=means.index,
        y=means,
        hue=highest,
        palette=mean_palette,
        marker="D",
        s=48,
        edgecolor="white",
        zorder=3,
        legend=False,
        ax=axis,
    )

    formatted_means = summary["MeanAPI"].map(
        lambda mean: f"{mean:.2f}".replace(".", ","), na_action="ignore"
    ).fillna("–")
    tick_labels = [f"{name}\nvid. {mean}" for name, mean in zip(WEEKDAYS, formatted_means)]
    axis.set_xticks(range(len(WEEKDAYS)), tick_labels)
    ticks = axis.get_xticklabels()
    for day in means.index[highest]:
        ticks[day].set(color=mean_palette[True], fontweight="bold")
    axis.set_xlim(-0.5, len(WEEKDAYS) - 0.5)
    axis.set_xlabel("")
    axis.set_ylabel("Dienos API")
    axis.set_title(f"Vidutinis dienos API pagal savaitės dieną ({city}, {year} m.)", loc="left", weight="bold")
    axis.legend(
        handles=[
            Line2D([], [], color=mean_palette[False], marker="D", markeredgecolor="white",
                   linestyle="none", markersize=7, label="Vidurkis"),
            Line2D([], [], color=median_color, linewidth=1.6, label="Mediana"),
        ],
        loc="upper right",
        frameon=False,
    )
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)
    sns.despine(ax=axis)
    axis.margins(y=0.12)
    return figure


def plot_budapest_weekday_api(observations):
    return plot_weekday_api(observations, city=BUDAPEST_CITY, year=YEAR)
