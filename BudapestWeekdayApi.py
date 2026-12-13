import matplotlib.pyplot as plt
import pandas as pd

from AirPollutionIndex import calculate_daily_api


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


def plot_budapest_weekday_api(observations):
    """Print Budapest's weekday API means and plot the daily distributions."""
    city_rows = observations.loc[
        observations["City"].eq("Budapest")
        & observations["Date"].between(f"{YEAR}-01-01", f"{YEAR + 1}-01-01", inclusive="left")
    ]
    daily_api = calculate_daily_api(city_rows).dropna(subset=["API"])
    if daily_api.empty:
        print(f"\nNo daily API observations for Budapest in {YEAR}.")
        return

    dates = pd.to_datetime(daily_api["Date"])
    weekdays = dates.dt.day_of_week
    api = daily_api["API"]
    summary = api.groupby(weekdays).agg(MeanAPI="mean", Days="size").reindex(range(len(WEEKDAYS)))
    summary["Days"] = summary["Days"].fillna(0).astype(int)
    summary = summary.rename_axis("Weekday")
    print(f"\nBudapest daily API by weekday in {YEAR} (through {dates.max():%Y-%m-%d})")
    labeled_summary = summary.rename(index=dict(enumerate(WEEKDAYS)))
    print(labeled_summary.to_string(float_format="{:.2f}".format, na_rep="n/a"))

    means = summary["MeanAPI"].dropna()
    highest = means.eq(means.max())
    mean_colors = highest.map({True: "#B44923", False: "#235C76"})

    figure, axis = plt.subplots(figsize=(11, 5.2), layout="constrained")
    boxes = axis.boxplot(
        [api.loc[weekdays.eq(day)].to_numpy() for day in means.index],
        positions=means.index.to_numpy(),
        widths=0.5,
        patch_artist=True,
        manage_ticks=False,
        boxprops={"facecolor": "#DAE6EE", "edgecolor": "#416985"},
        medianprops={"color": "#354859", "linewidth": 1.6},
        flierprops={"marker": "o", "markersize": 4, "markeredgecolor": "#647887"},
    )
    mean_points = axis.scatter(
        means.index, means, c=mean_colors, marker="D", s=48, edgecolors="white", zorder=3
    )

    formatted_means = summary["MeanAPI"].map(
        lambda mean: f"{mean:.2f}".replace(".", ","), na_action="ignore"
    ).fillna("–")
    tick_labels = [f"{name}\nvid. {mean}" for name, mean in zip(WEEKDAYS, formatted_means)]
    axis.set_xticks(range(len(WEEKDAYS)), tick_labels)
    ticks = axis.get_xticklabels()
    for day in means.index[highest]:
        ticks[day].set(color=mean_colors.loc[day], fontweight="bold")
    axis.set_xlim(-0.5, len(WEEKDAYS) - 0.5)
    axis.set_ylabel("Dienos API")
    axis.set_title(f"Vidutinis dienos API Budapešte pagal savaitės dieną {YEAR} m.", loc="left", weight="bold")
    axis.legend([mean_points, boxes["medians"][0]], ["Vidurkis", "Mediana"], loc="upper right", frameon=False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.margins(y=0.12)
    figure.supxlabel(f"Duomenys iki {dates.max():%Y-%m-%d}", fontsize=9)
    return figure
