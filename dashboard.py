"""Run the Hungarian air pollution analyses in a local Gradio dashboard."""

from pathlib import Path

import gradio as gr
import matplotlib
import pandas as pd
from requests import RequestException

from AirPollutionIndex import API_POLLUTANTS
from BudapestWeekdayApi import plot_budapest_weekday_api
from JuneApiPeaks import plot_monthly_api_peaks
from PecsApiForecast import plot_pecs_api_forecast
from main import (
    REPORT_URL,
    download_legacy_data,
    load_and_prepare_data,
    screen_hungarian_observations,
    urlDownload,
)


MONTH_NAMES = (
    "Sausis", "Vasaris", "Kovas", "Balandis", "Gegužė", "Birželis",
    "Liepa", "Rugpjūtis", "Rugsėjis", "Spalis", "Lapkritis", "Gruodis",
)


def load_dashboard_data(data_dir):
    quarterly_files = download_legacy_data(directory=data_dir, prefer_cached=True)
    cached_report = None
    try:
        recent_file = urlDownload(
            REPORT_URL, showProgress=True, check_generation=True, directory=data_dir
        )
    except RequestException:
        recent_file = max(
            data_dir.glob("waqi-covid19-airqualitydata-[0-9][0-9][0-9][0-9].csv"),
            default=None,
        )
        if recent_file is None:
            raise
        cached_report = recent_file.name

    observations = load_and_prepare_data(quarterly_files, recent_file)
    return screen_hungarian_observations(observations), cached_report


def create_dashboard(observations, *, cached_report=None):
    city_names = sorted(observations["City"].dropna().unique())
    api_dates = pd.to_datetime(
        observations.loc[observations["Specie"].isin(API_POLLUTANTS), "Date"], errors="coerce"
    ).dropna()
    years = sorted(api_dates.dt.year.unique().tolist(), reverse=True)
    latest = api_dates.max()

    def render_monthly_peaks(cities, year, month):
        if not years:
            return None, "Nėra dienos API duomenų."
        if not cities:
            return None, "Pasirinkite bent vieną miestą."
        if year is None or month is None:
            return None, "Pasirinkite metus ir mėnesį."

        year, month = int(year), int(month)
        figure = plot_monthly_api_peaks(observations, year=year, month=month, cities=cities)
        if figure is None:
            return None, f"Nėra pasirinktų miestų dienos API duomenų ({year:04d}-{month:02d})."
        return figure, ""

    def add_analysis_tab(tab_label, draw, empty_message):
        def render():
            try:
                figure = draw(observations)
            except RuntimeError as error:
                raise gr.Error(f"Nepavyko sukurti diagramos „{tab_label}“.") from error
            return figure, empty_message if figure is None else ""

        with gr.Tab(tab_label):
            plot = gr.Plot(show_label=False, container=False, format="png")
            message = gr.Markdown()

        dashboard.load(render, outputs=[plot, message], concurrency_id="matplotlib")

    title = "Vengrijos oro taršos indeksas"
    with gr.Blocks(title=title, analytics_enabled=False) as dashboard:
        gr.Markdown(f"# {title}")
        if cached_report:
            gr.Markdown(f"Nepavyko atnaujinti WAQI duomenų. Naudojamas vietinis failas **{cached_report}**.")

        with gr.Tab("Mėnesio API maksimumai"):
            cities = gr.CheckboxGroup(choices=city_names, value=city_names, label="Miestai")
            with gr.Row():
                year = gr.Dropdown(
                    choices=years, value=latest.year if years else None, label="Metai", multiselect=False
                )
                month = gr.Dropdown(
                    choices=[(name, number) for number, name in enumerate(MONTH_NAMES, start=1)],
                    value=latest.month if years else None,
                    label="Mėnuo",
                    multiselect=False,
                )
            peaks_plot = gr.Plot(show_label=False, container=False, format="png")
            peaks_message = gr.Markdown()

        gr.on(
            triggers=[dashboard.load, cities.input, year.input, month.input],
            fn=render_monthly_peaks,
            inputs=[cities, year, month],
            outputs=[peaks_plot, peaks_message],
            concurrency_id="matplotlib",
            trigger_mode="always_last",
        )
        add_analysis_tab(
            "Budapeštas pagal savaitės dieną",
            plot_budapest_weekday_api,
            "Nėra 2026 m. Budapešto dienos API duomenų.",
        )
        add_analysis_tab(
            "Pécs API prognozė",
            plot_pecs_api_forecast,
            "Prognozei nepakanka dienų su API, temperatūros ir drėgmės duomenimis.",
        )

    return dashboard


def main():
    matplotlib.use("Agg")
    data_dir = Path(__file__).resolve().parent / "data"
    observations, cached_report = load_dashboard_data(data_dir)
    create_dashboard(observations, cached_report=cached_report).launch(share=False)


if __name__ == "__main__":
    main()
