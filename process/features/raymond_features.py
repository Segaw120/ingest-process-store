"""
Feature engineering module for price/volume data.
Expected input DataFrame columns: open, high, low, close, volume.
All functions return pandas Series or DataFrames with the same index as input.
"""

import numpy as np
import pandas as pd


def ret1(df: pd.DataFrame) -> pd.Series:
    """1-period simple return."""
    return df['close'].pct_change().fillna(0.0)


def logret1(df: pd.DataFrame) -> pd.Series:
    """Log return: log(1 + ret1). Handles extreme negative values."""
    r1 = ret1(df)
    # Safeguard for values <= -1 (log undefined)
    r1_safe = r1.replace(-1, -0.999999)
    return np.log1p(r1_safe)


def tr(df: pd.DataFrame) -> pd.Series:
    """Simple true range proxy: high - low (clipped to >= 0)."""
    return (df['high'] - df['low']).clip(lower=0.0)


def rmean(df: pd.DataFrame, windows=(5, 10, 20)) -> pd.DataFrame:
    """Rolling mean return (pct_change) for each window."""
    close = df['close']
    out = pd.DataFrame(index=df.index)
    for w in windows:
        out[f'rmean_{w}'] = close.pct_change(w).fillna(0.0)
    return out


def vol(df: pd.DataFrame, windows=(5, 10, 20)) -> pd.DataFrame:
    """Rolling standard deviation of 1‑period returns."""
    r1 = ret1(df)
    out = pd.DataFrame(index=df.index)
    for w in windows:
        out[f'vol_{w}'] = r1.rolling(w).std().fillna(0.0)
    return out


def tr_mean(df: pd.DataFrame, windows=(5, 10, 20)) -> pd.DataFrame:
    """Rolling mean of true range."""
    tr_series = tr(df)
    out = pd.DataFrame(index=df.index)
    for w in windows:
        out[f'tr_mean_{w}'] = tr_series.rolling(w).mean().fillna(0.0)
    return out


def vol_z(df: pd.DataFrame, windows=(5, 10, 20)) -> pd.DataFrame:
    """
    Volume "z‑score" like feature:
    (short volume mean) - (longer volume mean)
    Longer window = max(1, w*3)
    """
    if 'volume' not in df.columns:
        # If volume missing, return zeros
        out = pd.DataFrame(index=df.index)
        for w in windows:
            out[f'vol_z_{w}'] = 0.0
        return out

    v = df['volume'].astype(float)
    out = pd.DataFrame(index=df.index)
    for w in windows:
        short_mean = v.rolling(w).mean()
        long_window = max(1, w * 3)
        long_mean = v.rolling(long_window).mean()
        out[f'vol_z_{w}'] = (short_mean - long_mean).fillna(0.0)
    return out


def mom(df: pd.DataFrame, windows=(5, 10, 20)) -> pd.DataFrame:
    """Momentum: close minus rolling mean over w periods."""
    close = df['close']
    out = pd.DataFrame(index=df.index)
    for w in windows:
        out[f'mom_{w}'] = (close - close.rolling(w).mean()).fillna(0.0)
    return out


def chanpos(df: pd.DataFrame, windows=(5, 10, 20)) -> pd.DataFrame:
    """
    Channel position: (close - roll_min) / (roll_max - roll_min)
    Values in [0,1]; missing replaced with 0.5.
    """
    close = df['close']
    out = pd.DataFrame(index=df.index)
    for w in windows:
        roll_max = close.rolling(w).max()
        roll_min = close.rolling(w).min()
        denom = (roll_max - roll_min).replace(0, np.nan)
        pos = (close - roll_min) / denom
        # Fill NaN (flat channel) with 0.5
        pos = pos.fillna(0.5)
        out[f'chanpos_{w}'] = pos.clip(0.0, 1.0)
    return out


def raw_gauge(features: pd.DataFrame) -> pd.Series:
    """
    Compute the raw gauge from pre‑computed features.
    Required columns in `features`:
        chanpos_20, mom_20, vol_20, rmean_20
    """
    chan_pos = features['chanpos_20']
    mom_norm = features['mom_20'] / (features['vol_20'] + 1e-8)
    trend_strength = np.tanh(features['rmean_20'] * 15.0)
    # vol_regime requires a rolling max over 200 periods; compute on the fly
    vol_20 = features['vol_20']
    vol_max_200 = vol_20.rolling(200, min_periods=1).max().fillna(1.0)
    vol_regime = 1.0 - vol_20 / (vol_max_200 + 1e-8)

    raw = (
        5.0 * (chan_pos - 0.5) * 2.0 +
        3.0 * np.clip(mom_norm / 2.0, -1.5, 1.5) +
        2.0 * trend_strength +
        1.0 * vol_regime
    )
    return raw


def health_gauge(raw: pd.Series) -> pd.Series:
    """Convert raw gauge to 0‑10 bounded health gauge."""
    return (raw + 10.0).clip(0.0, 10.0)


def compute_all_features(df: pd.DataFrame, windows=(5, 10, 20)) -> pd.DataFrame:
    """
    Convenience function that computes all engineered features
    and returns a single DataFrame with columns named as in the original script.
    """
    # Base features
    ret1_series = ret1(df).rename('ret1')
    logret1_series = logret1(df).rename('logret1')
    tr_series = tr(df).rename('tr')

    # Rolling features
    rmean_df = rmean(df, windows)
    vol_df = vol(df, windows)
    tr_mean_df = tr_mean(df, windows)
    vol_z_df = vol_z(df, windows)
    mom_df = mom(df, windows)
    chanpos_df = chanpos(df, windows)

    # Combine all
    features = pd.concat([
        ret1_series,
        logret1_series,
        tr_series,
        rmean_df,
        vol_df,
        tr_mean_df,
        vol_z_df,
        mom_df,
        chanpos_df
    ], axis=1)

    # Add gauge columns
    raw = raw_gauge(features)
    features['raw_gauge'] = raw
    features['health_gauge'] = health_gauge(raw)

    # Replace infs and fill any remaining NaNs
    features = features.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return features