from datetime import datetime, timedelta, time, timezone
import logging
import pandas as pd
import numpy as np
from dateutil.relativedelta import relativedelta

try:
    from yahooquery import Ticker as YahooTicker
except Exception:
    YahooTicker = None

logger = logging.getLogger(__name__)

class YahooDataFetcher:
    # Yahoo Finance API Limits
    INTERVAL_LIMITS = {
        "1m": timedelta(days=7),
        "2m": timedelta(days=60),
        "5m": timedelta(days=60),
        "15m": timedelta(days=60),
        "30m": timedelta(days=60),
        "60m": timedelta(days=730),
        "1h": timedelta(days=730),
        "1d": timedelta(days=3650),  # 10 Years
        "1wk": timedelta(days=7300),
        "1mo": timedelta(days=7300),
    }

    def __init__(self, symbol: str):
        if YahooTicker is None:
            raise ImportError("yahooquery is required. Install via pip install yahooquery")
        self.symbol = symbol
        self.ticker = YahooTicker(symbol)

    def _validate_interval_range(self, interval: str, start_dt: datetime, end_dt: datetime):
        """Checks if the requested range exceeds Yahoo's API limits for the interval."""
        max_delta = self.INTERVAL_LIMITS.get(interval)
        if max_delta and (end_dt - start_dt) > max_delta:
            logger.warning(f"Interval {interval} exceeds max range of {max_delta.days} days. Truncating.")
            return end_dt - max_delta
        return start_dt

    def parse_date_input(self, value, is_end=False):
        """
        Flexible parser for:
        - Datetimestamp (int/float)
        - Datetime string ("2026-01-01 12:00:00")
        - Date string ("2026-01-01")
        - Year (int, e.g., 2026)
        - Quarter string ("2026-Q1")
        """
        # Quarter Handling
        if isinstance(value, str) and "-Q" in value.upper():
            year, q = value.upper().split("-Q")
            month = (int(q) - 1) * 3 + 1
            start = datetime(int(year), month, 1)
            if is_end:
                return start + relativedelta(months=3, days=-1, hours=23, minutes=59)
            return start

        # Year Handling
        if isinstance(value, int) or (isinstance(value, str) and len(value) == 4 and value.isdigit()):
            if is_end:
                return datetime(int(value), 12, 31, 23, 59, 59)
            return datetime(int(value), 1, 1)

        # Datetimestamp
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, tz=timezone.utc)

        # General strings
        if isinstance(value, str):
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y/%m/%d"):
                try:
                    return datetime.strptime(value, fmt)
                except ValueError:
                    continue
        
        if isinstance(value, datetime):
            return value
        
        raise ValueError(f"Could not parse date input: {value}")

    def fetch_custom_history(self, start, end, interval="1d", include_live=True):
        """Main entry point for fetching with limit awareness and merging."""
        start_dt = self.parse_date_input(start)
        end_dt = self.parse_date_input(end, is_end=True)
        
        # Apply API Limits
        adjusted_start = self._validate_interval_range(interval, start_dt, end_dt)

        try:
            df = self.ticker.history(
                start=adjusted_start,
                end=end_dt,
                interval=interval
            )
        except Exception as e:
            logger.error(f"Fetch failed: {e}")
            return pd.DataFrame()

        if isinstance(df.index, pd.MultiIndex):
            df = df.reset_index(level=0, drop=True)

        # Merge snapshot if end date is today
        if include_live and end_dt.date() >= datetime.now().date():
            df = self._merge_snapshot(df, interval)

        return df

    def _merge_snapshot(self, df, interval):
        """Merges live price into the final row of the dataframe."""
        try:
            snap = self.ticker.price.get(self.symbol, {})
            live_price = snap.get("regularMarketPrice")
            if live_price and not df.empty:
                # Update last row with live data
                df.iloc[-1, df.columns.get_loc("close")] = live_price
                if "high" in snap: df.iloc[-1, df.columns.get_loc("high")] = max(df.iloc[-1]["high"], snap["high"])
                if "low" in snap: df.iloc[-1, df.columns.get_loc("low")] = min(df.iloc[-1]["low"], snap["low"])
        except Exception as e:
            logger.warning(f"Snapshot merge failed: {e}")
        return df

# --- TEST SCRIPT ---

if __name__ == "__main__":
    fetcher = YahooDataFetcher("GC=F")

    # 1. Fetch latest 2 quarters (1d interval)
    # If today is 2026-Q1, we fetch 2025-Q4 and 2026-Q1
    print("--- Fetching Latest 2 Quarters (1d) ---")
    q_start = "2025-Q4"
    q_end = "2026-Q1" # Assuming current date is within 2026-Q1
    df_quarters = fetcher.fetch_custom_history(start=q_start, end=q_end, interval="1d")
    print(df_quarters.tail(5))

    # 2. Mock Datetimestamp Range: Latest hour in 1m intervals
    print("\n--- Fetching Latest Hour (1m) via Timestamps ---")
    now_ts = datetime.now().timestamp()
    one_hour_ago_ts = now_ts - 3600
    
    df_minute = fetcher.fetch_custom_history(
        start=one_hour_ago_ts, 
        end=now_ts, 
        interval="1m"
    )
    print(df_minute.head(5))