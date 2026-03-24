"""
market_analyzer.py

A collection of functions to compute technical indicators, COT‑derived metrics,
a market health gauge (scaled 0–10), and configurable trading signals from merged
price and COT data.

Assumptions on input DataFrames:
- Price data: columns 'open', 'high', 'low', 'close', 'volume' (lowercase).
- COT data (raw): columns like 'commercial_long', 'commercial_short',
  'non_commercial_long', 'non_commercial_short'. If these are missing,
  the corresponding indicators cannot be computed.
- The module can be used after merging the two data sources on a common
  datetime column (usually 'date').
"""

import pandas as pd
import numpy as np


def calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add common technical indicators to a price DataFrame.

    Required columns: 'open', 'high', 'low', 'close', 'volume'.
    Adds: rvol, rsi, sma20, sma50, sma200, bb_upper, bb_lower, bb_width,
          atr, volatility, 52w_high, 52w_low, pct_from_52w_high, pct_from_52w_low.
    """
    if df.empty:
        return df

    df = df.copy()
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # RVOL (relative volume)
    df['rvol'] = volume / volume.rolling(20, min_periods=1).mean()

    # RSI (14 periods)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(upper=0)
    avg_gain = gain.rolling(14, min_periods=1).mean()
    avg_loss = loss.rolling(14, min_periods=1).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))

    # Moving averages
    df['sma20'] = close.rolling(20, min_periods=1).mean()
    df['sma50'] = close.rolling(50, min_periods=1).mean()
    df['sma200'] = close.rolling(200, min_periods=1).mean()

    # Bollinger Bands (20,2)
    df['bb_middle'] = close.rolling(20, min_periods=1).mean()
    bb_std = close.rolling(20, min_periods=1).std()
    df['bb_upper'] = df['bb_middle'] + 2 * bb_std
    df['bb_lower'] = df['bb_middle'] - 2 * bb_std
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle'].replace(0, np.nan)

    # ATR (14 periods)
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14, min_periods=1).mean()

    # Volatility (annualized %)
    df['volatility'] = close.pct_change().rolling(20, min_periods=1).std() * np.sqrt(252) * 100

    # 52‑week high/low
    df['52w_high'] = close.rolling(252, min_periods=1).max()
    df['52w_low'] = close.rolling(252, min_periods=1).min()
    df['pct_from_52w_high'] = (close / df['52w_high'] - 1) * 100
    df['pct_from_52w_low'] = (close / df['52w_low'] - 1) * 100

    return df


def calculate_cot_indicators(df: pd.DataFrame, window: int = 52) -> pd.DataFrame:
    """
    Compute net positions, position percentages, and rolling z‑scores from raw COT columns.

    Required columns: 'commercial_long', 'commercial_short',
                      'non_commercial_long', 'non_commercial_short'.
    (Also 'open_interest_all' can be used, but not strictly needed for these metrics.)

    Adds: commercial_net, non_commercial_net,
          commercial_position_pct, non_commercial_position_pct,
          commercial_net_zscore, non_commercial_net_zscore.
    """
    if df.empty:
        return df

    df = df.copy()

    # Net positions
    df['commercial_net'] = df['commercial_long'].fillna(0) - df['commercial_short'].fillna(0)
    df['non_commercial_net'] = df['non_commercial_long'].fillna(0) - df['non_commercial_short'].fillna(0)

    # Position percentage (long / (long+short))
    comm_total = df['commercial_long'] + df['commercial_short']
    df['commercial_position_pct'] = np.where(
        comm_total > 0,
        df['commercial_long'] / comm_total * 100,
        50.0
    )
    noncomm_total = df['non_commercial_long'] + df['non_commercial_short']
    df['non_commercial_position_pct'] = np.where(
        noncomm_total > 0,
        df['non_commercial_long'] / noncomm_total * 100,
        50.0
    )

    # Rolling z‑scores (window = number of reports, typically 52 weeks)
    for col in ['commercial_net', 'non_commercial_net']:
        mean_ = df[col].rolling(window, min_periods=1).mean()
        std_ = df[col].rolling(window, min_periods=1).std().replace(0, np.nan)
        df[f'{col}_zscore'] = (df[col] - mean_) / std_

    return df


def calculate_health_gauge(df: pd.DataFrame, scale_to_10: bool = True) -> pd.DataFrame:
    """
    Compute a market health gauge based on RVOL, RSI, ATR, and Bollinger Band width.

    Required columns: 'rvol', 'rsi', 'atr', 'bb_width' (produced by calculate_technical_indicators).
    Adds: rvol_norm, rsi_norm, atr_norm, bb_width_norm, health_gauge.

    Parameters
    ----------
    df : DataFrame
        Must contain the required columns.
    scale_to_10 : bool, default True
        If True, the final health_gauge is multiplied by 10 to range 0–10.
        If False, the gauge stays in the original 0–1 range.

    Returns
    -------
    DataFrame with the added columns.
    """
    if df.empty:
        return df

    df = df.copy()

    # Normalize each component using a 20‑period rolling max
    for col in ['rvol', 'atr', 'bb_width']:
        roll_max = df[col].rolling(20, min_periods=1).max()
        df[f'{col}_norm'] = df[col] / roll_max.replace(0, np.nan)

    # RSI is already 0–100; convert to 0–1
    df['rsi_norm'] = df['rsi'] / 100.0

    # Health gauge: lower volatility + higher liquidity = higher score
    df['health_gauge'] = (
        (1 - df['rvol_norm']) * 0.4 +
        (1 - df['atr_norm']) * 0.3 +
        (1 - df['bb_width_norm']) * 0.3
    )
    df['health_gauge'] = df['health_gauge'].clip(0, 1)

    # Optionally scale to 0‑10 for display
    if scale_to_10:
        df['health_gauge'] *= 10.0

    return df


def generate_signals(
    df: pd.DataFrame,
    rsi_oversold: float = 30,
    rsi_overbought: float = 70,
    zscore_threshold: float = 1.0,
    use_commercial: bool = False,
    health_low_threshold: float = None,
    health_high_threshold: float = None,
    health_col: str = 'health_gauge'
) -> pd.DataFrame:
    """
    Generate BUY/SELL/HOLD signals based on RSI, COT net‑position z‑scores, and optionally health gauge.

    Parameters
    ----------
    df : DataFrame
        Must contain 'rsi' and either 'non_commercial_net_zscore' (default)
        or 'commercial_net_zscore' (if use_commercial=True).
    rsi_oversold : float, default 30
        RSI level below which the market is considered oversold.
    rsi_overbought : float, default 70
        RSI level above which the market is considered overbought.
    zscore_threshold : float, default 1.0
        Absolute z‑score value considered extreme.
    use_commercial : bool, default False
        If True, use commercial traders' net z‑score instead of non‑commercial.
    health_low_threshold : float, optional
        If provided, a BUY signal also requires health_gauge < this value.
    health_high_threshold : float, optional
        If provided, a SELL signal also requires health_gauge > this value.
    health_col : str, default 'health_gauge'
        Name of the column containing the health gauge (useful if you kept the raw 0–1 scale).

    Returns
    -------
    DataFrame with an added 'signal' column.
    """
    if df.empty:
        return df

    df = df.copy()
    df['signal'] = 'HOLD'

    z_col = 'commercial_net_zscore' if use_commercial else 'non_commercial_net_zscore'
    if z_col not in df.columns:
        raise ValueError(f"Column '{z_col}' not found in DataFrame. Run calculate_cot_indicators first.")

    # Base conditions
    buy_condition = (df['rsi'] < rsi_oversold) & (df[z_col] < -zscore_threshold)
    sell_condition = (df['rsi'] > rsi_overbought) & (df[z_col] > zscore_threshold)

    # Apply health gauge filters if thresholds are provided
    if health_low_threshold is not None and health_col in df.columns:
        buy_condition = buy_condition & (df[health_col] < health_low_threshold)
    if health_high_threshold is not None and health_col in df.columns:
        sell_condition = sell_condition & (df[health_col] > health_high_threshold)

    df.loc[buy_condition, 'signal'] = 'BUY'
    df.loc[sell_condition, 'signal'] = 'SELL'

    return df