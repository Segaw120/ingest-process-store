import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class DataValidator:
    """
    Module for verifying, cleaning, and preparing market data for processing.
    """

    def __init__(self, df: pd.DataFrame, ticker: str, start_date, end_date, interval: str = "1d"):
        self.df = df.copy()
        self.ticker = ticker
        self.start_date = self._to_datetime(start_date)
        self.end_date = self._to_datetime(end_date)
        self.interval = interval
        self.required_columns = ["open", "high", "low", "close", "volume"]

    def _to_datetime(self, val):
        if isinstance(val, (int, float)): # Timestamp
            return datetime.fromtimestamp(val)
        if isinstance(val, str):
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
                try: return datetime.strptime(val, fmt)
                except: continue
        return pd.to_datetime(val)

    def verify_ticker(self) -> bool:
        """Checks if the dataframe corresponds to the requested ticker."""
        # If Yahooquery returns a MultiIndex, 'symbol' is level 0
        if isinstance(self.df.index, pd.MultiIndex):
            actual_tickers = self.df.index.get_level_values(0).unique()
            return self.ticker in actual_tickers
        
        # If it's a flat DF, look for a 'symbol' column if present
        if 'symbol' in self.df.columns:
            return (self.df['symbol'] == self.ticker).all()
        
        # If no symbol info, we assume external tracking (log warning)
        logger.info(f"Ticker verification: No 'symbol' column found, assuming valid for {self.ticker}")
        return True

    def verify_date_range(self, tolerance_days: int = 3) -> bool:
        """Checks if the DF start/end dates match the request within a tolerance."""
        if self.df.empty:
            return False
        
        df_start = self.df.index.min()
        df_end = self.df.index.max()
        
        # Ensure comparison is possible (normalize to date if needed)
        start_match = abs((df_start - self.start_date).days) <= tolerance_days
        end_match = abs((df_end - self.end_date).days) <= tolerance_days
        
        return start_match and end_match

    def verify_dimensions(self) -> bool:
        """
        Validates if the row count is realistic for the interval.
        Logic: 1 month approx 20-22 1d bars.
        """
        actual_rows = len(self.df)
        
        if self.interval == "1d":
            # Use numpy busday_count for business days (approx trading days)
            expected_rows = np.busday_count(self.start_date.date(), self.end_date.date())
            # Allow 10% variance for holidays/partial months
            return expected_rows * 0.8 <= actual_rows <= expected_rows * 1.2
        
        elif self.interval == "1m":
            delta_minutes = (self.end_date - self.start_date).total_seconds() / 60
            return delta_minutes * 0.7 <= actual_rows <= delta_minutes * 1.1
        
        return True # Default pass for other intervals

    def clean_missing_fields(self, method: str = "ffill"):
        """
        Identifies missing columns/NaNs and cleans them.
        1. Ensures all OHLCV columns exist.
        2. Fills NaN values using forward fill (market standard).
        """
        # 1. Check for missing columns
        for col in self.required_columns:
            if col not in self.df.columns:
                logger.warning(f"Missing column {col}. Creating with NaNs.")
                self.df[col] = np.nan

        # 2. Drop rows where all price data is NaN
        initial_len = len(self.df)
        self.df = self.df.dropna(how='all', subset=["open", "high", "low", "close"])
        
        # 3. Fill remaining NaNs (e.g., volume gaps or specific price holes)
        if method == "ffill":
            self.df = self.df.ffill().bfill()
        
        logger.info(f"Cleaned {initial_len - len(self.df)} empty rows.")
        return self.df

    def validate_and_prepare(self):
        """
        Executes the full pipeline. 
        Returns (Cleaned DataFrame, Success Boolean, Error List)
        """
        errors = []
        
        if not self.verify_ticker():
            errors.append("Ticker mismatch")
        
        if not self.verify_date_range():
            errors.append("Date range out of bounds")
            
        if not self.verify_dimensions():
            errors.append(f"Dimension mismatch for interval {self.interval}")

        # Clean regardless of errors to try and salvage data
        self.df = self.clean_missing_fields()
        
        # Check for critical failure (no data left)
        if self.df.empty:
            errors.append("DataFrame is empty after cleaning")
            return self.df, False, errors

        success = len(errors) == 0
        return self.df, success, errors

# --- Example Usage ---
if __name__ == "__main__":
    # Mock data
    data = {
        'open': [100, 101, np.nan, 103],
        'high': [102, 102, np.nan, 104],
        'low': [99, 100, np.nan, 102],
        'close': [101, 102, np.nan, 103],
        'volume': [1000, 1100, 0, 1200]
    }
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    mock_df = pd.DataFrame(data, index=dates)

    validator = DataValidator(
        df=mock_df, 
        ticker="GC=F", 
        start_date="2024-01-01", 
        end_date="2024-01-04", 
        interval="1d"
    )

    cleaned_df, is_valid, logs = validator.validate_and_prepare()
    print(f"Is Valid: {is_valid}")
    print(f"Errors: {logs}")
    print(cleaned_df)