#. 1 Prepare Python environment
import calplot
import matplotlib.pyplot as plt
import pandas as pd


API_POLLUTANTS = ("pm10", "pm25", "no2", "o3", "so2", "co")
API_CITY = "Budapest"


def calculate_daily_api(observations):
    """Average repeated summaries and take the daily maximum of available pollutants."""
    pollutant_rows = observations.loc[observations["Specie"].isin(API_POLLUTANTS)]
    daily_pollutants = (
        pollutant_rows.assign(Value=pd.to_numeric(pollutant_rows["Value"], errors="coerce"))
        .pivot_table(
            index=["Date", "Country", "City"], columns="Specie", values="Value", aggfunc="mean"
        )
        .reindex(columns=API_POLLUTANTS)
        .rename_axis(columns=None)
    )
    return daily_pollutants.assign(
        PollutantsAvailable=daily_pollutants.notna().sum(axis=1),
        API=daily_pollutants.max(axis=1, skipna=True),
    ).reset_index()


def plot_api(observations, *, city=API_CITY):
    """Print daily API statistics and build plots from a country's cleaned observations."""
    #. 5 Pivot and calculate API
    data_table_api = calculate_daily_api(observations)
    complete_days = data_table_api["PollutantsAvailable"].eq(len(API_POLLUTANTS)).sum()
    observed_days = data_table_api["API"].notna().sum()
    print(f"\nDaily API ({complete_days:,} complete and {observed_days - complete_days:,} partial city-days)")
    print(data_table_api.to_string(index=False, max_rows=10))

    #. 6 API statistics and plots
    city_api = data_table_api.loc[
        data_table_api["City"].eq(city)
        & data_table_api["Date"].ge("2019-01-01")
        & data_table_api["API"].notna(),
        ["Date", "Country", "API", "PollutantsAvailable"],
    ]
    if city_api.empty:
        print(f"\nNo daily API observations for {city} from 2019 onward.")
        return

    location = f"{city}, {city_api['Country'].iat[0]}"
    city_api = city_api.set_index(pd.DatetimeIndex(city_api["Date"])).sort_index()
    api_series = city_api["API"].asfreq("D")
    has_all_pollutants = city_api["PollutantsAvailable"].eq(len(API_POLLUTANTS))
    yearly_api = api_series.groupby(api_series.index.year).describe().rename_axis("Year")
    yearly_api["CompleteDays"] = has_all_pollutants.groupby(city_api.index.year).sum().reindex(
        yearly_api.index, fill_value=0
    )
    print(f"\nYearly API statistics for {location}")
    print(yearly_api)

    calendar, _ = calplot.calplot(
        api_series,
        how=None,
        dropzero=False,
        cmap="YlOrRd",
        suptitle=f"API calendar for {location}",
        suptitle_kws={"y": 0.99},
        yearlabel_kws={"fontname": "DejaVu Sans", "fontsize": 14},
    )
    calendar.subplots_adjust(top=1 - 0.45 / calendar.get_figheight())
    _, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    axis.plot(api_series.index, api_series, linewidth=1, marker=".", markersize=3)
    partial_api = city_api.loc[~has_all_pollutants, "API"]
    if not partial_api.empty:
        axis.scatter(partial_api.index, partial_api, color="#B44923", s=14, label="Partial API", zorder=3)
        axis.legend()
    axis.set(title=f"Daily API in {location}", ylabel="API", xlabel="Date")
    axis.grid(alpha=0.35)
