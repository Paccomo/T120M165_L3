#. 1 Prepare Python environment
import re
from email.message import Message
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

import calplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dask import compute, delayed
from dask.diagnostics import ProgressBar
from eu_country_codes import COUNTRY_CODES
from tqdm import tqdm

from AirPollutionIndex import API_POLLUTANTS, plot_api
from BudapestWeekdayApi import plot_budapest_weekday_api
from JuneApiPeaks import plot_june_api_peaks
from PecsApiForecast import plot_pecs_api_forecast
from HungaryMonthlyApi import plot_hungary_monthly_api
from BudapestPm10 import plot_budapest_pm10
from DominantPollutant2026 import plot_dominant_pollutants


REPORT_URL = "https://aqicn.org/data-platform/covid19/report/39374-7694ec07/"
OBSERVATION_COLUMNS = ["Date", "Country", "City", "Specie", "Value"]
EXTREME_AQI_REVIEW_THRESHOLD = 300
HUNGARIAN_AQI_MAX = 500
THI_COUNTRY = "HU"
THI_CITY = "Szeged"


def urlDownload(urlLink, showProgress=False, *, check_generation=False, directory="."):
    with requests.get(urlLink, stream=True, timeout=60) as response:
        response.raise_for_status()

        headers = Message()
        headers["Content-Disposition"] = response.headers.get("Content-Disposition", "")
        file_name = headers.get_filename()
        if not file_name or file_name in {".", ".."} or any(
            character in file_name for character in "/\\:"
        ):
            raise ValueError(f"Missing or invalid download filename for {urlLink}")

        content_length = response.headers.get("Content-Length")
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            content_length = None
        file_size = int(content_length) if content_length is not None else None
        destination = Path(directory) / file_name
        chunks = response.iter_content(chunk_size=64 * 1024)
        first_chunk = b""
        if (
            file_size is not None
            and destination.is_file()
            and destination.stat().st_size == file_size
        ):
            if not check_generation:
                return str(destination)

            first_chunk = next(chunks, b"")
            if re.search(rb"(?m)^# Data-Set Generated on [^\r\n]+\r?\n", first_chunk):
                with destination.open("rb") as existing:
                    if existing.read(len(first_chunk)) == first_chunk:
                        if showProgress:
                            print(f"{file_name} is up to date")
                        return str(destination)

        destination.parent.mkdir(parents=True, exist_ok=True)
        temp_file = NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False)
        temp_path = Path(temp_file.name)
        try:
            with temp_file, tqdm(
                total=file_size, desc=file_name, unit="B", unit_scale=True,
                disable=not showProgress,
            ) as progress:
                for chunk in chain((first_chunk,), chunks):
                    temp_file.write(chunk)
                    progress.update(len(chunk))

            if file_size is not None and temp_path.stat().st_size != file_size:
                raise OSError(f"Incomplete download of {file_name}")
            temp_path.replace(destination)
        finally:
            temp_path.unlink(missing_ok=True)

    return str(destination)


def download_legacy_data(urls=None, *, directory=".", prefer_cached=False):
    """Fetch quarterly CSVs in URL order, optionally reusing cached default archives."""
    if urls is None:
        periods = [
            f"{year}Q{quarter}"
            for year in range(2019, 2026)
            for quarter in range(1, 5)
        ]
        if prefer_cached:
            paths = [Path(directory) / f"waqi-covid19-airqualitydata-{period}.csv" for period in periods]
            downloads = [
                str(path)
                if path.is_file()
                else delayed(urlDownload)(f"{REPORT_URL}{period}", directory=directory)
                for period, path in zip(periods, paths)
            ]
            return compute(*downloads, scheduler="threads")
        urls = [f"{REPORT_URL}{period}" for period in periods]

    downloads = [delayed(urlDownload)(url, directory=directory) for url in urls]
    return compute(*downloads, scheduler="threads")


def read_eu_csv(filename):
    table = pd.read_csv(
        filename,
        skiprows=4,
        usecols=["Date", "Country", "City", "Specie", "median", "min", "max", "count"],
    )
    return table.loc[table["Country"].isin(COUNTRY_CODES)].rename(columns={"median": "Value"})


def load_and_prepare_data(quarterly_files, recent_file):
    """Return the sorted, deduplicated EU observations from the downloaded CSVs."""
    quarterly_reads = [delayed(read_eu_csv)(filename) for filename in quarterly_files]
    quarterly_tables = compute(*quarterly_reads, scheduler="threads", num_workers=8)
    recent_table = read_eu_csv(recent_file)

    data = pd.concat([*quarterly_tables, recent_table], ignore_index=True)
    data = data.sort_values(["Country", "City", "Date"])
    return data.drop_duplicates(subset=OBSERVATION_COLUMNS, ignore_index=True)


def screen_hungarian_observations(observations, *, report=False):
    """Keep Hungarian observations after validating their daily pollutant summaries."""
    hungarian_rows = observations.loc[observations["Country"].eq("HU")]
    hungarian_aqi = hungarian_rows.loc[hungarian_rows["Specie"].isin(API_POLLUTANTS)]
    aqi_summary = hungarian_aqi[["count", "min", "Value", "max"]].apply(
        pd.to_numeric, errors="coerce"
    )
    sample_count = aqi_summary["count"]
    daily_min = aqi_summary["min"]
    daily_max = aqi_summary["max"]
    has_finite_summary = np.isfinite(aqi_summary.to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    valid_aqi = (
        has_finite_summary
        & sample_count.gt(0)
        & sample_count.mod(1).eq(0)
        & daily_min.ge(0)
        & aqi_summary["Value"].between(daily_min, daily_max)
        & (sample_count.ne(1) | daily_min.eq(daily_max))
    ).fillna(False)
    above_aqi_limit = valid_aqi & aqi_summary["Value"].gt(HUNGARIAN_AQI_MAX)
    excluded_aqi_index = hungarian_aqi.index[~valid_aqi | above_aqi_limit]
    cleaned = hungarian_rows.drop(index=excluded_aqi_index)[OBSERVATION_COLUMNS]

    if report:
        invalid_aqi = hungarian_aqi.loc[~valid_aqi]
        print(f"\nInvalid Hungarian pollutant summaries excluded ({len(invalid_aqi)} rows)")
        if not invalid_aqi.empty:
            print(invalid_aqi.to_string(index=False))
        print(f"\nHungarian AQI values above {HUNGARIAN_AQI_MAX} excluded ({above_aqi_limit.sum()} rows)")
        print(f"\nHungarian observations after AQI screening ({len(cleaned)} rows)")
        print(cleaned)

    return cleaned


def main():
    #. 2 Download data files
    data_dir = Path(__file__).resolve().parent / "data"
    with ProgressBar():
        quarterly_files = download_legacy_data(directory=data_dir)
    print(f"{len(quarterly_files)} quarterly CSV files ready in {data_dir}")

    recent_file = urlDownload(
        REPORT_URL, showProgress=True, check_generation=True, directory=data_dir
    )
    print(f"Latest CSV ready at {recent_file}")

    #. 3 Load and prepare data
    data_table_eu = load_and_prepare_data(quarterly_files, recent_file)
    print(data_table_eu[OBSERVATION_COLUMNS])

    #. 4 Check and select vars
    print("Distinct Specie values:", sorted(data_table_eu["Specie"].dropna().unique()))

    excluded_weather = [
        "pressure", "wind-speed", "wind-gust", "wind speed", "wind gust", "dew", "precipitation",
    ]
    excluded_pollutants = ["wd", "aqi", "uvi", "pm1", "neph", "mepaqi"]
    specie_percentages = 100 * data_table_eu["Specie"].value_counts() / len(data_table_eu)
    reported_percentages = specie_percentages.drop(
        index=excluded_weather + excluded_pollutants, errors="ignore"
    )
    print("\nSpecie share of all EU observations (%)")
    print(reported_percentages.to_frame().T.to_string(index=False))

    is_api_pollutant = data_table_eu["Specie"].isin(API_POLLUTANTS)
    aqi_values = pd.to_numeric(data_table_eu["Value"], errors="coerce")
    is_extreme_aqi = is_api_pollutant & aqi_values.ge(EXTREME_AQI_REVIEW_THRESHOLD)
    flagged_aqi = data_table_eu.loc[is_extreme_aqi]
    print(f"\nDaily AQI >= {EXTREME_AQI_REVIEW_THRESHOLD} flagged for review ({len(flagged_aqi)} rows)")
    if not flagged_aqi.empty:
        print(flagged_aqi.to_string(index=False))

    data_table_hu = screen_hungarian_observations(data_table_eu, report=True)

    # selected_vars = ["temperature", "humidity"]
    # selected_data = data_table_eu.loc[data_table_eu["Specie"].isin(selected_vars)].copy()
    # selected_data["Value"] = pd.to_numeric(selected_data["Value"], errors="coerce")
    # print("\nDaily temperature and humidity statistics")
    # print(selected_data.groupby("Specie")["Value"].describe())
    # print(selected_data)
    #
    # data_table_eu = selected_data.groupby(
    #     ["Date", "Country", "City", "Specie"], as_index=False
    # )["Value"].mean()
    # print("\nMean daily temperature and humidity by city")
    # print(data_table_eu)

    #. 5 Pivot and calculate THI
    # data_table_thi = (
    #     data_table_eu.pivot(index=["Date", "Country", "City"], columns="Specie", values="Value")
    #     .reindex(columns=selected_vars)
    #     .rename_axis(columns=None)
    #     .reset_index()
    # )
    # temperature = data_table_thi["temperature"]
    # humidity_fraction = data_table_thi["humidity"] / 100
    # data_table_thi["THI"] = 0.8 * temperature + humidity_fraction * (temperature - 14.4) + 46.4
    # data_table_thi = data_table_thi.dropna(subset=["THI"])
    # print("\nDaily Temperature Humidity Index (THI) by city")
    # print(data_table_thi)
    #
    # #. 6 THI statistics and plots
    # city_thi = data_table_thi.loc[
    #     data_table_thi["Country"].eq(THI_COUNTRY)
    #     & data_table_thi["City"].eq(THI_CITY)
    #     & data_table_thi["Date"].ge("2019-01-01"),
    #     ["Date", "THI"],
    # ]
    # location = f"{THI_CITY}, {THI_COUNTRY}"
    # if city_thi.empty:
    #     print(f"\nNo daily THI observations for {location} from 2019 onward.")
    #     return
    #
    # thi_series = pd.Series(
    #     city_thi["THI"].to_numpy(), index=pd.DatetimeIndex(city_thi["Date"]), name="THI"
    # ).sort_index()
    # yearly_thi = thi_series.groupby(thi_series.index.year).describe().rename_axis("Year")
    # print(f"\nYearly THI statistics for {location}")
    # print(yearly_thi)
    #
    # calendar, _ = calplot.calplot(
    #     thi_series,
    #     how=None,
    #     dropzero=False,
    #     cmap="coolwarm",
    #     suptitle=f"THI calendar for {location}",
    #     suptitle_kws={"y": 0.99},
    #     yearlabel_kws={"fontname": "DejaVu Sans", "fontsize": 14},
    # )
    # calendar.subplots_adjust(top=1 - 0.45 / calendar.get_figheight())
    # _, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    # thi_series.asfreq("D").plot(
    #     ax=axis, title=f"Daily THI in {location}", ylabel="THI", xlabel="Date", lw=1, grid=True
    # )
    # plt.show()

    # Create analysis plots from the cleaned Hungarian observations.
    # plot_api(data_table_hu)
    plot_june_api_peaks(data_table_hu)
    plot_budapest_weekday_api(data_table_hu)
    plot_pecs_api_forecast(data_table_hu)
    plot_hungary_monthly_api(data_table_hu)
    plot_budapest_pm10(data_table_hu)
    plot_dominant_pollutants(data_table_hu)
    plt.show()


if __name__ == "__main__":
    main()
