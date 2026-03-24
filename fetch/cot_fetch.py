import pandas as pd
from sodapy import Socrata
from datetime import datetime, timedelta, timezone
import logging
from dateutil.relativedelta import relativedelta

# Configure logging
logger = logging.getLogger(__name__)

class COTDataFetcher:
    """
    Robust fetcher for CFTC Commitment of Traders (COT) data using Socrata API.
    Handles release timing logic and flexible date range selection.
    """
    
    DATASET_ID = "6dca-aqww"  # Legacy Combined Reports
    DOMAIN = "publicreporting.cftc.gov"
    
    REQUIRED_FIELDS = [
        "market_and_exchange_names", "report_date_as_yyyy_mm_dd", "yyyy_report_week_ww",
        "contract_market_name", "cftc_contract_market_code", "cftc_market_code",
        "cftc_region_code", "cftc_commodity_code", "commodity_name", "open_interest_all",
        "noncomm_positions_long_all", "noncomm_positions_short_all", "noncomm_positions_spread_all",
        "comm_positions_long_all", "comm_positions_short_all", "nonrept_positions_long_all",
        "nonrept_positions_short_all"
    ]

    def __init__(self, app_token=None):
        # Unauthenticated client works but is subject to stricter throttling
        self.client = Socrata(self.DOMAIN, app_token)

    def is_too_early_for_release(self, now_utc: datetime) -> bool:
        """
        COT data is released Fridays at 3:30 PM ET (20:30 UTC).
        Checks if the current time is before the weekly release.
        """
        # Current Friday release window
        release_today = now_utc.replace(hour=20, minute=30, second=0, microsecond=0)
        
        # If today is Friday but before 20:30 UTC, or if it's earlier in the week
        is_friday = now_utc.weekday() == 4
        if is_friday and now_utc < release_today:
            return True
        if now_utc.weekday() < 4: # Mon-Thu
            return True
        return False

    def parse_date_input(self, value, is_end=False):
        """Standardized date parser for Quarters, Years, Timestamps, and Strings."""
        if isinstance(value, str) and "-Q" in value.upper():
            year, q = value.upper().split("-Q")
            month = (int(q) - 1) * 3 + 1
            start = datetime(int(year), month, 1)
            return start + relativedelta(months=3, days=-1) if is_end else start

        if isinstance(value, (int, float)): # Timestamp
            return datetime.fromtimestamp(value, tz=timezone.utc)

        if isinstance(value, str) and len(value) == 4 and value.isdigit(): # Year
            return datetime(int(value), 12, 31) if is_end else datetime(int(value), 1, 1)

        return pd.to_datetime(value)

    def fetch_cot_data(self, cot_name: str, start, end):
        """
        Fetches COT data for a specific asset name within a date range.
        Handles the SoQL 'where' clause and limit adherence.
        """
        start_dt = self.parse_date_input(start)
        end_dt = self.parse_date_input(end, is_end=True)
        
        now_utc = datetime.now(timezone.utc)
        
        # Adjust end_date if user is requesting data that hasn't been released yet
        if end_dt > now_utc and self.is_too_early_for_release(now_utc):
            logger.info("Requested end date is in the future/pre-release. Capping at current date.")
            end_dt = now_utc

        # Format for SoQL (Socrata Query Language)
        start_str = start_dt.strftime("%Y-%m-%dT%H:%M:%S")
        end_str = end_dt.strftime("%Y-%m-%dT%H:%M:%S")

        # Construct Query
        where_clause = (
            f"market_and_exchange_names = '{cot_name}' AND "
            f"report_date_as_yyyy_mm_dd >= '{start_str}' AND "
            f"report_date_as_yyyy_mm_dd <= '{end_str}'"
        )
        
        select_fields = ", ".join(self.REQUIRED_FIELDS)

        try:
            results = self.client.get(
                self.DATASET_ID,
                select=select_fields,
                where=where_clause,
                order="report_date_as_yyyy_mm_dd DESC",
                limit=5000
            )
            
            if not results:
                return pd.DataFrame()

            df = pd.DataFrame.from_records(results)
            
            # Convert numeric fields
            numeric_cols = [col for col in df.columns if "_all" in col or "_code" in col]
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
            df['report_date_as_yyyy_mm_dd'] = pd.to_datetime(df['report_date_as_yyyy_mm_dd'])
            df.set_index('report_date_as_yyyy_mm_dd', inplace=True)
            
            return df.sort_index()

        except Exception as e:
            logger.error(f"Sodapy fetch failed: {e}")
            return pd.DataFrame()

# --- TEST SCRIPT ---
if __name__ == "__main__":
    fetcher = COTDataFetcher()
    
    # 1. Fetch latest 2 quarters for Gold
    print("--- Fetching Gold COT (2025-Q4 to 2026-Q1) ---")
    df_gold = fetcher.fetch_cot_data(
        cot_name="GOLD - COMMODITY EXCHANGE INC.",
        start="2025-Q4",
        end="2026-Q1"
    )
    if not df_gold.empty:
        print(df_gold[['noncomm_positions_long_all', 'noncomm_positions_short_all']].tail())
    else:
        print("No data found for the specified range.")

    # 2. Mock Datetimestamp Range: Fetch specific month
    print("\n--- Fetching S&P 500 COT via Timestamps ---")
    target_start = datetime(2025, 1, 1).timestamp()
    target_end = datetime(2025, 2, 1).timestamp()
    
    df_spx = fetcher.fetch_cot_data(
        cot_name="E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE",
        start=target_start,
        end=target_end
    )
    print(f"Rows fetched: {len(df_spx)}")