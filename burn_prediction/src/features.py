import pandas as pd
import numpy as np

def create_features(df):
    """
    Create meaningful features such as:
    - month, day of year, hour of day
    - season
    - region clustering using latitude and longitude
    - brightness intensity
    - historical burn frequency
    """
    print("Generating features...")
    df = df.copy()

    # Temporal features
    df['month'] = df['acq_date'].dt.month
    df['day_of_year'] = df['acq_date'].dt.dayofyear
    
    # Define hour if available (if acq_time is e.g., 1420 for 14:20)
    if 'acq_time' in df.columns:
        # Some FIRMS data has time as an integer (e.g. 1030 -> 10:30)
        df['hour_of_day'] = (df['acq_time'] // 100).astype(int)
    else:
        df['hour_of_day'] = 12 # Default if missing
        
    # Season (using Northern Hemisphere mapping generally suited for India's burn seasons)
    # Mapping to 1: Winter, 2: Spring/Pre-monsoon, 3: Monsoon, 4: Post-monsoon/Autumn
    season_map = {1:1, 2:1, 3:2, 4:2, 5:2, 6:3, 7:3, 8:3, 9:3, 10:4, 11:4, 12:1}
    df['season'] = df['month'].map(season_map)
    
    # Indian context specific: Harvest seasons (April-May: Rabi, Oct-Nov: Kharif)
    df['is_harvest_season'] = df['month'].isin([4, 5, 10, 11]).astype(int)

    # Region clustering: Spatial Binning (approximating 10km-50km zones depending on decimal rounding)
    df['lat_bin'] = (df['latitude'] * 10).round() / 10
    df['lon_bin'] = (df['longitude'] * 10).round() / 10
    df['region_cluster'] = df['lat_bin'].astype(str) + '_' + df['lon_bin'].astype(str)

    # Intensity Metrics
    if 'brightness' in df.columns:
        df['is_extreme_bright'] = (df['brightness'] > df['brightness'].quantile(0.90)).astype(int)
        
    if 'frp' in df.columns:
        df['is_high_frp'] = (df['frp'] > df['frp'].quantile(0.75)).astype(int)

    return df

def aggregate_historical_frequency(df):
    """
    Calculate historical burn frequency per region
    (Requires sorting by date)
    """
    print("Aggregating historical burn frequency...")
    
    # Sort chronologically to prevent data leakage
    df = df.sort_values(by=['region_cluster', 'acq_date'])
    
    # Calculate a trailing 7-day burn frequency for each cluster
    # We create a dummy column to count occurences
    df['burn_event'] = 1
    
    # Using rolling windows on dates:
    # Set index to date for rolling ops
    temp_df = df.set_index('acq_date')
    
    # Group by cluster and calculate rolling sum over 7 days, excluding the current day
    # Shift is needed so we don't count the current day's fire in the history
    historical_counts = (
        temp_df.groupby('region_cluster')['burn_event']
        .transform(lambda x: x.rolling('7D').sum().shift(1, fill_value=0))
    )
    
    df['historical_7d_burn_freq'] = historical_counts.values
    df = df.drop(columns=['burn_event'])
    
    return df
