from data.build_aggregate import build_aggregate_data
from data.build_profiles import build_final_profiles
from data.downloads import download_fred, download_un


def rebuild_final_data():
    """Rebuild final_data from intermediate_data (taken from separate microdata pipeline),
    raw_data (taken directly from original sources), and downloaded_data.
    """
    build_aggregate_data()  # makes aggregate_series.csv and laborforce_growth.csv
    build_final_profiles()  # makes profiles.csv

def rebuild_downloaded_data():
    """Redownload data in downloaded_data from original sources and recompile into csvs"""
    download_fred()
    download_un()
