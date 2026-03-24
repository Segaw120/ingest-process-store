import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class COTDataValidator:
    """
    Module for verifying, cleaning, and preparing COT data for processing.
    Ensures alignment with weekly reporting cycles and required position fields.
    """

    def __init__(self, df: pd.DataFrame, cot_name: str, start_date, end_date):
        self.df = df.copy()
        self.cot_name = cot_name
        self.start_date = self._to_datetime(start_date)
        self.end_date = self._to_datetime(end_date)
        
        # Core fields required for net-positioning and sentiment calculations
        self.required_fields = [
            "noncomm_positions_long_all", 
            "noncomm_positions_short_all",
            "open_interest_all",
            "comm_positions_long_all",
            "comm_positions_short_all"
        ]

    def _to_datetime(self, val):
        if isinstance(val, (int, float)): 
            return datetime.fromtimestamp(val)
        return pd.to_datetime(val)

    def verify_asset_name(self) -> bool:
        """Checks if the data belongs to the requested market name."""
        if self.df.empty:
            return False
        
        # Check if 'market_and_exchange_names' column exists and contains our target
        if 'market_and_exchange_names' in self.df.columns:
            actual_names = self.df['market_and_exchange_names'].unique()
            return self.cot_name in actual_names
        
        # If the fetcher stripped the name column after setting index, we assume valid
        # but log for traceability
        logger.info(f"Asset verification: 'market_and_exchange_names' column absent, assuming valid.")
        return True

    def verify_date_range(self, tolerance_days: int = 7) -> bool:
        """
        Checks if the COT date range matches requests.
        Note: COT data is weekly, so tolerance is wider (7 days).
        """
        if self.df.empty:
            return False
        
        df_start = self.df.index.min()
        df_end = self.df.index.max()
        
        start_match = abs((df_start - self.start_date).days) <= tolerance_days
        end_match = abs((df_end - self.end_date).days) <= tolerance_days
        
        return start_match and end_match

    def verify_dimensions(self) -> bool:
        """
        Validates row count based on weekly frequency.
        Logic: 1 Quarter ~= 13 rows; 1 Year ~= 52 rows.
        """
        if self.df.empty:
            return False

        delta_weeks = (self.end_date - self.start_date).days / 7
        actual_rows = len(self.df)
        
        # Allow a small margin for holiday-delayed reports
        return (delta_weeks * 0.8) <= actual_rows <= (delta_weeks * 1.2)

    def clean_missing_fields(self, fill_method: str = "ffill"):
        """
        1. Ensures all positional columns exist.
        2. Fills missing values to maintain time-series continuity.
        """
        # 1. Ensure columns exist
        for col in self.required_fields:
            if col not in self.df.columns:
                logger.warning(f"COT Field {col} missing. Initializing with 0.")
                self.df[col] = 0

        # 2. Convert to numeric just in case
        for col in self.required_fields:
            self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

        # 3. Handle NaNs
        initial_na_count = self.df[self.required_fields].isna().sum().sum()
        if initial_na_count > 0:
            if fill_method == "ffill":
                self.df = self.df.sort_index().ffill().bfill()
            logger.info(f"Cleaned {initial_na_count} NaN values in COT position fields.")
        
        return self.df

    def validate_and_prepare(self):
        """
        Executes the full COT validation pipeline.
        Returns (Cleaned DataFrame, Success Boolean, Error List)
        """
        errors = []
        
        if not self.verify_asset_name():
            errors.append(f"Market name mismatch: Expected {self.cot_name}")
        
        if not self.verify_date_range():
            errors.append("Date range coverage insufficient for weekly COT reporting")
            
        if not self.verify_dimensions():
            errors.append("Significant gaps found in weekly COT sequence")

        # Clean the data even if validation has warnings
        self.df = self.clean_missing_fields()
        
        if self.df.empty:
            errors.append("DataFrame empty after cleaning")
            return self.df, False, errors

        success = len(errors) == 0
        return self.df, success, errors

# --- Example Usage ---
if __name__ == "__main__":
    # Mock COT data (Weekly)
    data = {
        'market_and_exchange_names': ["GOLD - COMMODITY EXCHANGE INC."] * 3,
        'noncomm_positions_long_all': [200000, np.nan, 210000],
        'noncomm_positions_short_all': [50000, 55000, 52000],
        'open_interest_all': [500000, 510000, 505000]
    }
    dates = pd.to_datetime(["2024-01-02", "2024-01-09", "2024-01-16"])
    mock_df = pd.DataFrame(data, index=dates)

    validator = COTDataValidator(
        df=mock_df,
        cot_name="GOLD - COMMODITY EXCHANGE INC.",
        start_date="2024-01-01",
        end_date="2024-01-20"
    )

    cleaned_df, is_valid, logs = validator.validate_and_prepare()
    print(f"Is Valid: {is_valid}")
    print(f"Errors Found: {logs}")
    print(cleaned_df)