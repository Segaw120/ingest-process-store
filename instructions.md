1. Ingest data using APIs
- Yahooquery[x]
    - Goal: Get the latest price data of commodity, Indicies and currencies
    - Objective:
        - Store a ticker map json tree(@yahoo_mapping.json)
        - Enrich ticker map with
            - Correlatory Tickers
            - CFTC COT Names
            - Asset Group

        - Create modules for dynamically fetching yahooquery price data with all intervals, date ranges and adheres to yahoo finance api limits (How many 1 mins can be fetched) @custom-yahooquery-fetching.py
            - 1m-1d intervals (All available in yahooquery)
                - Fetching Limits (Ex. 1m: 7 days, 5m: 60 days, 15m: 3 months, 30m: 6 months, 60m: 2 years, 1d: 10 years)
            - Date Range selector
                - Datetimestamp feature: Select to fetch date range using datetimestamps (Ex. 2026-01-01 00:00:00 to 2026-01-01 00:00:00)
                - Datetime feature: Select to fetch date range using datetime (Ex. 2026-01-01 00:00:00 to 2026-01-01 00:00:00)
                - Date feature: Select to fetch date range using date (Ex. 2026-01-01 to 2026-01-01)
                - Year Feature: Select to fetch date range using year (Ex. 2026 to 2026)
                - Quarter Feature: Select to fetch date range using quarter (Ex. 2026-Q1)

            - Fetching methods
                - .history()
                - .price.get()

            - Asset Selection methods
                - YahooTicker()

        Note: Test by creating a fetching script that fetches the latest 2 quarters of GC=F for 1d interval including the current date (use @custom-yahooquery-fetching.py as inspiration for latest date completion and merging). Additionally, create a mock datetimestamp range to fetch the latest hour in 1m intervals (GC=F too)

        - Add function for fetching the latest price dataframe with custom market fetch (@custom-yahooquery-fetching.py) that uses previous module
        - Verify full, clean and prepared data for processing (feauture generation...etc.)
            - Check if asset ticker matches requested ticker
            - Check if df daterange matches with requested 
            - Check if dimensions match request dimensions (1month = 20 1d)
            - Check for missing fields 
                - Clean missing fields
- CFTC SODAPY for COT data [x]
    - Goal: Get the latest COT data of commodity
    - Objective:
        - Store a CFTC asset name map json tree
        - Enrich ticker map with
            - Correlatory Assest (COT names)
            - Yahoo Ticker
            - Asset Group

        - Create a module for dynamically fetching COT data with all date ranges and adheres to CFTC SODAPY API limits (Is it too early to get this week's COT data)
            - Example:
                '''
                #!/usr/bin/env python

# make sure to install these packages before running:
# pip install pandas
# pip install sodapy

import pandas as pd
from sodapy import Socrata

# Unauthenticated client only works with public data sets. Note 'None'
# in place of application token, and no username or password:
client = Socrata("publicreporting.cftc.gov", None)

# Example authenticated client (needed for non-public datasets):
# client = Socrata(publicreporting.cftc.gov,
#                  MyAppToken,
#                  username="user@example.com",
#                  password="AFakePassword")

# First 2000 results, returned as JSON from API / converted to Python list of
# dictionaries by sodapy.
results = client.get("6dca-aqww", limit=2000)

# Convert to pandas DataFrame
results_df = pd.DataFrame.from_records(results)
                '''
            - CFTC DB URL: 6dca-aqww
            - Fields to fetch:
                - market_and_exchange_names
                - report_date_as_yyyy_mm_dd
                - yyyy_report_week_ww
                - contract_market_name
                - cftc_contract_market_code
                - cftc_market_code
                - cftc_region_code
                - cftc_commodity_code
                - commodity_name
                - open_interest_all
                - noncomm_positions_long_all
                - noncomm_positions_short_all
                - noncomm_postions_spread_all
                - comm_positions_long_all
                - comm_positions_short_all
                - nonrept_positions_long_all
                - nonrept_positions_short_all
        - Add function for fetching the latest COT data of multiple assets that uses previous module
        - Verify full, clean and prepared data for processing (analytics...etc.)


2. Process for inference
- Feature/Analtics Generation []
    - Goal: Prepare the ingested data for ML training or/and inference
    - Objective:
        - Create a module for each feature/analytics needed
            - Features:
                - raymond_feautres: Features needed to train and/or infer raymond models

            - Analytics:
                - cot_analytics: Analytics for COT data
                    - This week's Difference: (OldLong - OldShort) + (NewLong - NewShort)/(New Long + New Short)
                    - 
        - Add function for choosing features/analytics modules and generating features/analytics 
        - Verify full, clean and processed data for storing, training or inference 
- ML Inference Preperation []
    - Goal: Prepare features for existing ML models
    - Objectives:
        - Create modules for aggregate feature/analytics generations
        - Add a function for choosing aggregate feature generation module
        Verify full clean and processed data for storing or inference


3. Store in Supabase DB
- Add/Update/Upsert modules []
- Reset/Remove/Replace modules []
- Map processed dfs to DB tables []


FYI: The tagged scripts reside in the project root directory
