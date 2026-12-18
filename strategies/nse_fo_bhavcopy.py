"""NSE F&O bhavcopy rows for NIFTY, one parquet per day (download with `nsefo-lake nse-bhavcopy`).

    from nse_fo_bhavcopy import load_day, load_range
"""
from nsefo_lake.download.nse_bhavcopy import download, load_day, load_range  # noqa: F401
