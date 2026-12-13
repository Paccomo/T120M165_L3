import matplotlib.pyplot as plt
import pandas as pd


CITY = "Budapest"
SPECIE = "pm10"
YEAR = 2026
POLLUTANT_LABELS = {
    "pm10": "PM10",
    "pm25": "PM2.5",
    "no2": "NO2",
    "o3": "O3",
    "so2": "SO2",
    "co": "CO",
}
AQI_BANDS = ((50, "Gera (≤ 50)"), (100, "Vidutinė (≤ 100)"))
MONTHS = ("Sau", "Vas", "Kov", "Bal", "Geg", "Bir", "Lie", "Rgp", "Rgs", "Spa", "Lap", "Gru")


def pollutant_year_series(observations, *, city, specie, year):
    """Daily AQI sub-index of one pollutant in a city during a year, repeated summaries averaged."""
    rows = observations.loc[
        observations["City"].eq(city)
        & observations["Specie"].eq(specie)
        & observations["Date"].between(f"{year:04d}-01-01", f"{year + 1:04d}-01-01", inclusive="left")
    ]
    values = pd.to_numeric(rows["Value"], errors="coerce")
    return values.groupby(pd.to_datetime(rows["Date"])).mean().dropna().sort_index().rename(specie)


def plot_pollutant_year(observations, *, city, specie, year):
    """Print and plot how a pollutant changed in a city during a year."""
    label = POLLUTANT_LABELS.get(specie, specie.upper())
    series = pollutant_year_series(observations, city=city, specie=specie, year=year)
    if series.empty:
        print(f"\nNo {label} observations for {city} in {year}.")
        return None

    monthly = series.groupby(series.index.month).agg(Mean="mean", Min="min", Max="max", Days="size")
    peak_date = series.idxmax()
    print(f"\n{city} daily {label} AQI in {year} ({len(series)} days through {series.index.max():%Y-%m-%d})")
    print(
        f"Mean {series.mean():.1f}, median {series.median():.1f}, "
        f"max {series.max():.1f} on {peak_date:%Y-%m-%d}; "
        f"days above 50: {int(series.gt(50).sum())}, above 100: {int(series.gt(100).sum())}"
    )
    print(monthly.rename(index=lambda month: f"{year}-{month:02d}").to_string(float_format="{:.1f}".format))

    daily = series.asfreq("D")
    rolling = daily.rolling(7, min_periods=4).mean()

    figure, (line_axis, bar_axis) = plt.subplots(
        2, 1, figsize=(11, 7.5), layout="constrained", height_ratios=(1.6, 1)
    )
    line_axis.plot(daily.index, daily, color="#416985", linewidth=0.9, alpha=0.55, label=f"Dienos {label}")
    line_axis.plot(rolling.index, rolling, color="#235C76", linewidth=2, label="7 dienų slenkantis vidurkis")
    for level, band in AQI_BANDS:
        line_axis.axhline(level, color="#647887", linestyle="--", linewidth=0.9)
        line_axis.annotate(band, (daily.index[0], level), xytext=(2, 3), textcoords="offset points",
                           fontsize=8, color="#647887")
    line_axis.scatter(peak_date, series.max(), color="#B44923", zorder=3)
    line_axis.annotate(
        f"{series.max():.0f} ({peak_date:%m-%d})",
        (peak_date, series.max()),
        xytext=(6, 4),
        textcoords="offset points",
        color="#B44923",
        weight="bold",
    )
    line_axis.set_ylabel(f"{label} AQI subindeksas")
    line_axis.set_title(f"Kaip kito {label}? ({city}, {year} m.)", loc="left", weight="bold")
    line_axis.legend(frameon=False, loc="upper right")
    line_axis.set_ylim(bottom=0)
    line_axis.grid(axis="y", alpha=0.25)
    line_axis.spines[["top", "right"]].set_visible(False)

    highest = monthly["Mean"].eq(monthly["Mean"].max())
    colors = highest.map({True: "#B44923", False: "#416985"})
    bars = bar_axis.bar([MONTHS[month - 1] for month in monthly.index], monthly["Mean"], color=colors, width=0.65)
    bar_axis.bar_label(bars, labels=[f"{value:.0f}" for value in monthly["Mean"]], padding=3, fontsize=9)
    bar_axis.set_ylabel("Mėnesio vidurkis")
    bar_axis.set_axisbelow(True)
    bar_axis.grid(axis="y", alpha=0.25)
    bar_axis.spines[["top", "right"]].set_visible(False)
    bar_axis.margins(y=0.15)
    figure.supxlabel(f"Duomenys iki {series.index.max():%Y-%m-%d}; reikšmės – US EPA AQI skalė", fontsize=9)
    return figure


def plot_budapest_pm10(observations):
    return plot_pollutant_year(observations, city=CITY, specie=SPECIE, year=YEAR)
