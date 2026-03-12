import pandas as pd
import numpy as np

def load_and_preprocess_data(filepath):
    """
    1. Load the dataset using pandas
    2. Convert date and time into a proper datetime column
    3. Remove unnecessary columns
    4. Handle missing values
    5. Convert categorical values (day/night etc.)
    """
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # 2. Convert date into proper datetime (ignoring acq_time if it's separate or merging it)
    if 'acq_date' in df.columns:
        df['acq_date'] = pd.to_datetime(df['acq_date'])
    
    # 4. Handle missing values 
    # For a satellite dataset, we typically drop rows with missing core coordinates/dates or fill numerical cols with medians
    initial_len = len(df)
    df = df.dropna(subset=['latitude', 'longitude', 'acq_date'])
    print(f"Dropped {initial_len - len(df)} rows due to missing critical geospatial/temporal data.")

    # Fill remaining numerical NaNs with median
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # 5. Convert categorical values
    if 'daynight' in df.columns:
        # Convert 'D'/'N' or 'day'/'night' to 1 (day) and 0 (night)
        df['is_day'] = df['daynight'].astype(str).str.lower().apply(lambda x: 1 if x in ['d', 'day'] else 0)
    
    if 'satellite' in df.columns:
        df['is_aqua'] = (df['satellite'] == 'Aqua').astype(int)
        df['is_terra'] = (df['satellite'] == 'Terra').astype(int)

    # 3. Remove unnecessary original columns that we've encoded or don't need
    cols_to_drop = ['scan', 'track', 'version', 'daynight', 'satellite', 'instrument', 'type', 'confidence']
    # 'confidence' is often dropped or used for labels; let's convert it to numeric if it's text, else leave it. 
    # The error 'could not convert string to float: 'MODIS'' indicates string columns remain.
    # Check column types and drop object columns not explicitly handled.
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Force any remaining categorical/object columns to be dropped if they are string-like
    # to avoid strictly numerical model errors in scikit-learn
    object_cols = df.select_dtypes(include=['object', 'string']).columns
    if len(object_cols) > 0:
        print(f"Dropping remaining string/object columns to prevent float conversion errors: {list(object_cols)}")
        df = df.drop(columns=object_cols)

    print("Preprocessing complete.")
    return df
