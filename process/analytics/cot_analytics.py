"""
cot_analytics.py

Analytics module for CFTC Commitment of Traders (COT) data.
Provides functions to compute common metrics from DataFrames returned by COTDataFetcher.

Expected DataFrame columns (from COTDataFetcher.REQUIRED_FIELDS):
    - noncomm_positions_long_all
    - noncomm_positions_short_all
    - comm_positions_long_all
    - comm_positions_short_all
    - nonrept_positions_long_all
    - nonrept_positions_short_all
    - open_interest_all
    - (spread columns are optional but not used here)

The DataFrame must have a DatetimeIndex named 'report_date_as_yyyy_mm_dd'.
"""

import pandas as pd
import numpy as np


def _ensure_sorted(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the DataFrame sorted by its DatetimeIndex."""
    if not df.index.is_monotonic_increasing:
        return df.sort_index()
    return df.copy()


def net_positions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute net (long - short) positions for each trader category.

    Adds columns:
        net_noncommercial
        net_commercial
        net_nonreportable

    Parameters
    ----------
    df : pd.DataFrame
        COT data with the required columns.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with new net position columns.
    """
    df = _ensure_sorted(df)
    df['net_noncommercial'] = df['noncomm_positions_long_all'] - df['noncomm_positions_short_all']
    df['net_commercial'] = df['comm_positions_long_all'] - df['comm_positions_short_all']
    df['net_nonreportable'] = df['nonrept_positions_long_all'] - df['nonrept_positions_short_all']
    return df


def position_percentages(df: pd.DataFrame, report_index: int = -1) -> pd.DataFrame:
    """
    Calculate long and short percentages for each trader group for a specific report.

    Parameters
    ----------
    df : pd.DataFrame
        COT data with the required columns.
    report_index : int, default -1
        Index position of the report to analyze (default is the latest).

    Returns
    -------
    pd.DataFrame
        DataFrame with index = trader groups, columns = ['Long (%)', 'Short (%)'].
    """
    df = _ensure_sorted(df)
    if df.empty:
        return pd.DataFrame(columns=['Long (%)', 'Short (%)'])

    # Get the desired report
    try:
        row = df.iloc[report_index]
    except IndexError:
        raise ValueError(f"Report index {report_index} is out of bounds for DataFrame with {len(df)} rows.")

    def pct(long_val, short_val):
        total = long_val + short_val
        if total > 0:
            return (long_val / total) * 100, (short_val / total) * 100
        return 0.0, 0.0

    groups = ['Non-Commercial', 'Commercial', 'Non-Reportable']
    longs = []
    shorts = []

    for group in groups:
        if group == 'Non-Commercial':
            l, s = pct(row['noncomm_positions_long_all'], row['noncomm_positions_short_all'])
        elif group == 'Commercial':
            l, s = pct(row['comm_positions_long_all'], row['comm_positions_short_all'])
        else:  # Non-Reportable
            l, s = pct(row['nonrept_positions_long_all'], row['nonrept_positions_short_all'])
        longs.append(l)
        shorts.append(s)

    return pd.DataFrame({
        'Long (%)': longs,
        'Short (%)': shorts
    }, index=groups)


def net_change_ratio(df: pd.DataFrame, latest_idx: int = -1, prev_idx: int = -2) -> pd.DataFrame:
    """
    Compute the change in net position ratio between two reports.

    The ratio for a report is defined as:
        (long - short) / (long + short)

    The change is the difference between the latest and previous ratios,
    expressed as a percentage point change (multiplied by 100).

    Parameters
    ----------
    df : pd.DataFrame
        COT data with the required columns.
    latest_idx : int, default -1
        Index of the newer report.
    prev_idx : int, default -2
        Index of the older report.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['group', 'change_in_net_pct'] for the three trader groups.
    """
    df = _ensure_sorted(df)
    if len(df) < 2:
        raise ValueError("At least two reports are required to compute net change ratio.")

    try:
        latest = df.iloc[latest_idx]
        prev = df.iloc[prev_idx]
    except IndexError:
        raise ValueError("Report indices out of bounds.")

    def ratio_diff(latest_long, latest_short, prev_long, prev_short):
        # Ratio for each period
        latest_total = latest_long + latest_short
        prev_total = prev_long + prev_short
        latest_ratio = (latest_long - latest_short) / latest_total if latest_total != 0 else 0
        prev_ratio = (prev_long - prev_short) / prev_total if prev_total != 0 else 0
        # Difference in percentage points
        return (latest_ratio - prev_ratio) * 100

    groups = ['Non-Commercial', 'Commercial', 'Non-Reportable']
    changes = [
        ratio_diff(
            latest['noncomm_positions_long_all'], latest['noncomm_positions_short_all'],
            prev['noncomm_positions_long_all'], prev['noncomm_positions_short_all']
        ),
        ratio_diff(
            latest['comm_positions_long_all'], latest['comm_positions_short_all'],
            prev['comm_positions_long_all'], prev['comm_positions_short_all']
        ),
        ratio_diff(
            latest['nonrept_positions_long_all'], latest['nonrept_positions_short_all'],
            prev['nonrept_positions_long_all'], prev['nonrept_positions_short_all']
        )
    ]

    return pd.DataFrame({
        'group': groups,
        'change_in_net_pct': changes
    })


def open_interest_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the percentage of open interest held by each trader category.
    Uses the spread positions for noncommercial and commercial, and treats
    nonreportable as residual (already captured in long+short).

    For noncommercial: long + short + spread = total noncommercial positions.
    For commercial: long + short + spread = total commercial positions.
    For nonreportable: long + short (no spread) = total nonreportable positions.

    Parameters
    ----------
    df : pd.DataFrame
        COT data with required columns, including spread if available.
        If spread columns are missing, they are treated as zero.

    Returns
    -------
    pd.DataFrame
        DataFrame with index = trader groups, columns = ['OI_Share (%)'] for the latest report.
    """
    df = _ensure_sorted(df)
    if df.empty:
        return pd.DataFrame(columns=['OI_Share (%)'])

    latest = df.iloc[-1]
    oi = latest['open_interest_all']

    # Use spread columns if present, otherwise 0
    noncomm_spread = latest.get('noncomm_positions_spread_all', 0)
    comm_spread = latest.get('comm_positions_spread_all', 0)

    noncomm_total = (latest['noncomm_positions_long_all'] +
                     latest['noncomm_positions_short_all'] +
                     noncomm_spread)
    comm_total = (latest['comm_positions_long_all'] +
                  latest['comm_positions_short_all'] +
                  comm_spread)
    nonrept_total = (latest['nonrept_positions_long_all'] +
                     latest['nonrept_positions_short_all'])

    if oi > 0:
        shares = [noncomm_total / oi * 100, comm_total / oi * 100, nonrept_total / oi * 100]
    else:
        shares = [0.0, 0.0, 0.0]

    return pd.DataFrame({
        'OI_Share (%)': shares
    }, index=['Non-Commercial', 'Commercial', 'Non-Reportable'])


def all_metrics(df: pd.DataFrame) -> dict:
    """
    Convenience function to compute all available metrics for the latest report(s).

    Returns a dictionary containing:
        - 'latest_positions': DataFrame from position_percentages()
        - 'oi_breakdown': DataFrame from open_interest_breakdown()
        - 'net_change': DataFrame from net_change_ratio() if at least 2 rows, else None
    """
    result = {}
    result['latest_positions'] = position_percentages(df)
    result['oi_breakdown'] = open_interest_breakdown(df)
    if len(df) >= 2:
        result['net_change'] = net_change_ratio(df)
    else:
        result['net_change'] = None
    return result