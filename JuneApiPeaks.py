import matplotlib.pyplot as plt

from AirPollutionIndex import API_POLLUTANTS, calculate_daily_api


JUNE_START = "2026-06-01"
JUNE_END = "2026-07-01"
JUNE_DAYS = 30


def summarize_june_api_peaks(observations):
    """Find each city's peak observed daily API and its June coverage."""
    cities = observations["City"].dropna().unique()
    june_rows = observations.loc[observations["Date"].between(JUNE_START, JUNE_END, inclusive="left")]
    observed_days = calculate_daily_api(june_rows).dropna(subset=["API"])
    complete_days = observed_days.loc[observed_days["PollutantsAvailable"].eq(len(API_POLLUTANTS))]

    peaks = (
        observed_days.sort_values(["API", "Date"], ascending=[False, True])
        .drop_duplicates("City")
        .set_index("City")[["API", "Date", "PollutantsAvailable"]]
        .rename(columns={"API": "PeakAPI", "Date": "PeakDate", "PollutantsAvailable": "PeakPollutants"})
        .reindex(cities)
    )
    peaks["PeakPollutants"] = peaks["PeakPollutants"].astype("Int64")
    peaks["ObservedDays"] = observed_days.groupby("City").size().reindex(peaks.index, fill_value=0)
    peaks["CompleteDays"] = complete_days.groupby("City").size().reindex(peaks.index, fill_value=0)
    return peaks.sort_values(["PeakAPI", "City"], ascending=[False, True]).reset_index()


def plot_june_api_peaks(observations):
    summary = summarize_june_api_peaks(observations)
    print("\nPeak daily API by city in June 2026")
    print(summary.to_string(index=False, na_rep="n/a"))

    ranked = summary.dropna(subset=["PeakAPI"])
    missing_cities = summary.loc[summary["ObservedDays"].eq(0), "City"]
    if not missing_cities.empty:
        print("Cities without a daily API in June:", ", ".join(missing_cities))
    if ranked.empty:
        return

    highest_api = ranked["PeakAPI"].max()
    colors = ranked["PeakAPI"].eq(highest_api).map({True: "#B44923", False: "#416985"})
    labels = [
        f"{row.PeakAPI:g}  ·  {row.PeakDate}  ·  {row.PeakPollutants}/{len(API_POLLUTANTS)} teršalų"
        f"  ·  {row.ObservedDays}/{JUNE_DAYS} d."
        for row in ranked.itertuples(index=False)
    ]

    figure, axis = plt.subplots(figsize=(11, 0.53 * len(ranked) + 1.8), layout="constrained")
    bars = axis.barh(ranked["City"], ranked["PeakAPI"], color=colors, height=0.65)
    axis.invert_yaxis()
    axis.bar_label(bars, labels=labels, padding=6)
    axis.set_title("Didžiausias dienos API Vengrijos miestuose 2026 m. birželį", loc="left", weight="bold")
    axis.set_xlabel("Didžiausias dienos API")
    axis.set_xlim(0, max(highest_api, 1) * 1.42)
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=0.25)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    if not missing_cities.empty:
        figure.supxlabel(f"Dienos API neapskaičiuotas miestuose – {', '.join(missing_cities)}", fontsize=9)
    return figure
