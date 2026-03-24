# rvol_gapup.py
"""
RVOL gap‑up detection module with session name support.

Expects a DataFrame with at least a datetime column and a volume column.
Computes RVOL using a rolling average of volume, then detects if the mean RVOL
during a specified open window (GMT+3) on the latest day is significantly higher
than on the previous day.
"""

import pandas as pd
from datetime import timedelta
from typing import Optional, Tuple, Union, List

# Default session hour mappings (GMT+3)
SESSION_HOURS = {
    "London": [10, 11],   # 10:00-11:00 GMT+3
    "NY": [16, 17],       # 16:00-17:00 GMT+3
    "Asian": [3, 4],      # 03:00-04:00 GMT+3
}


def resolve_open_hours(open_hours: Union[str, List[int]]) -> List[int]:
    """
    Convert a session name to a list of hours (GMT+3).

    Parameters
    ----------
    open_hours : str or list of int
        If string, must be one of the keys in SESSION_HOURS.
        If list, returned as is.

    Returns
    -------
    list of int
        Hours (0‑23) defining the open window.

    Raises
    ------
    ValueError
        If the string is not a known session name.
    """
    if isinstance(open_hours, str):
        try:
            return SESSION_HOURS[open_hours]
        except KeyError:
            raise ValueError(
                f"Unknown session name '{open_hours}'. "
                f"Available: {list(SESSION_HOURS.keys())}"
            )
    return open_hours


def compute_rvol(
    df: pd.DataFrame,
    window: int = 120,
    datetime_col: str = "date",
    volume_col: str = "volume"
) -> pd.DataFrame:
    """
    Add RVOL (relative volume) and GMT+3 datetime columns to the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing at least `datetime_col` and `volume_col`.
    window : int, default 120
        Rolling window size (in rows) for average volume calculation.
    datetime_col : str, default "date"
        Name of the column containing datetime information (assumed UTC).
    volume_col : str, default "volume"
        Name of the column containing volume data.

    Returns
    -------
    pd.DataFrame
        DataFrame with added columns:
        - 'datetime_gmt3' : datetime in GMT+3
        - 'datetime_gmt3_str' : string representation of GMT+3 datetime
        - 'avg_volume' : rolling average volume (NaN for first `window-1` rows)
        - 'rvol' : volume / avg_volume
    """
    df = df.copy()
    # Ensure datetime column is proper datetime
    df["datetime"] = pd.to_datetime(df[datetime_col])
    df = df.sort_values("datetime")

    # Convert to GMT+3 (original app used this fixed offset)
    df["datetime_gmt3"] = df["datetime"] + timedelta(hours=3)
    df["datetime_gmt3_str"] = df["datetime_gmt3"].dt.strftime(
        "%Y-%m-%dT%H:%M:%S+03:00"
    )

    # Rolling average volume (min_periods = window gives NaN for early rows)
    df["avg_volume"] = df[volume_col].rolling(window=window).mean()
    df["rvol"] = df[volume_col] / df["avg_volume"]

    return df


def detect_gap_up(
    df: pd.DataFrame,
    open_hours: Union[str, List[int]],
    threshold: float = 1.5,
    latest_day: Optional[pd.Timestamp] = None
) -> Tuple[bool, Optional[float], Optional[float]]:
    """
    Detect if a gap up occurred in RVOL during the specified open window.

    Compares the mean RVOL during `open_hours` on the latest available day
    with the same hours on the previous day. If the ratio current/previous
    meets or exceeds `threshold`, a gap up is considered detected.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing at least 'datetime_gmt3' and 'rvol' columns
        (typically produced by `compute_rvol`).
    open_hours : str or list of int
        If string, one of the predefined session names:
        "London" (10‑11), "NY" (16‑17), "Asian" (3‑4).
        If list, a custom list of hours (GMT+3, 0‑23) defining the open window.
    threshold : float, default 1.5
        Minimum ratio (current_mean / previous_mean) to qualify as a gap up.
    latest_day : pd.Timestamp, optional
        Date to use as the "latest day". If not provided, the maximum date
        present in the DataFrame is used.

    Returns
    -------
    (bool, float, float)
        - gap_up_detected : True if ratio >= threshold.
        - curr_mean : mean RVOL during open window on the latest day (or None).
        - prev_mean : mean RVOL during open window on the previous day (or None).
    """
    if df.empty:
        return False, None, None

    # Resolve open_hours if it's a string
    hour_list = resolve_open_hours(open_hours)

    df = df.copy()

    # Ensure required columns exist
    if "datetime_gmt3" not in df.columns or "rvol" not in df.columns:
        raise ValueError(
            "DataFrame must have 'datetime_gmt3' and 'rvol' columns. "
            "Run compute_rvol() first."
        )

    # Convert to datetime and extract date/hour (GMT+3)
    df["datetime_gmt3_dt"] = pd.to_datetime(df["datetime_gmt3"], errors="coerce")
    df = df.dropna(subset=["datetime_gmt3_dt"])
    df = df.sort_values("datetime_gmt3_dt", ascending=False)
    df["date_gmt3"] = df["datetime_gmt3_dt"].dt.date
    df["hour_gmt3"] = df["datetime_gmt3_dt"].dt.hour

    if df.empty:
        return False, None, None

    # Determine the latest day
    if latest_day is None:
        latest_day = df.iloc[0]["date_gmt3"]
    else:
        # Convert to date if a Timestamp was provided
        latest_day = pd.to_datetime(latest_day).date()

    prev_day = latest_day - timedelta(days=1)

    # RVOL during open window on each day
    curr_open = df[
        (df["date_gmt3"] == latest_day) & (df["hour_gmt3"].isin(hour_list))
    ]["rvol"]
    prev_open = df[
        (df["date_gmt3"] == prev_day) & (df["hour_gmt3"].isin(hour_list))
    ]["rvol"]

    if curr_open.empty or prev_open.empty:
        return False, None, None

    curr_mean = curr_open.mean()
    prev_mean = prev_open.mean()

    if prev_mean == 0 or pd.isna(prev_mean):
        return False, curr_mean, prev_mean

    gap_ratio = curr_mean / prev_mean
    return gap_ratio >= threshold, curr_mean, prev_mean