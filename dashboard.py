"""Run the Hungarian air pollution analyses in a local Gradio dashboard."""

from pathlib import Path

import gradio as gr
import matplotlib
from requests import RequestException

from BudapestPm10 import plot_budapest_pm10
from BudapestWeekdayApi import plot_budapest_weekday_api
from DominantPollutant2026 import plot_dominant_pollutants
from HungaryMonthlyApi import plot_hungary_monthly_api
from JuneApiPeaks import plot_june_api_peaks
from PecsApiForecast import plot_pecs_api_forecast
from main import (
    REPORT_URL,
    download_legacy_data,
    load_and_prepare_data,
    screen_hungarian_observations,
    urlDownload,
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

        add_analysis_tab(
            "API pagal mėnesį",
            plot_hungary_monthly_api,
            "Nėra Vengrijos dienos API duomenų.",
        )
        add_analysis_tab(
            "PM10 Budapešte 2026",
            plot_budapest_pm10,
            "Nėra 2026 m. Budapešto PM10 duomenų.",
        )
        add_analysis_tab(
            "Birželio API maksimumai",
            plot_june_api_peaks,
            "Nėra 2026 m. birželio dienos API duomenų.",
        )
        add_analysis_tab(
            "Budapeštas pagal savaitės dieną",
            plot_budapest_weekday_api,
            "Nėra 2026 m. Budapešto dienos API duomenų.",
        )
        add_analysis_tab(
            "Dominuojantis teršalas 2026",
            plot_dominant_pollutants,
            "Nėra 2026 m. dienos API duomenų.",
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
