"""
Data preprocessing and feature engineering module
Handles cleaning, merging, and feature creation
"""

import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.preprocessing import StandardScaler


class DataPreprocessor:
    """Clean and prepare data for modeling"""
    
    def __init__(self, energy_freq: str = "30T", target_freq: str = "30T"):
        """
        Initialize preprocessor
        
        Args:
            energy_freq: Frequency of energy data
            target_freq: Target frequency after resampling
        """
        self.energy_freq = energy_freq
        self.target_freq = target_freq
        self.scaler = StandardScaler()
        
    def clean_energy_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean energy consumption data
        
        Args:
            df: Raw energy DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        print("\nCleaning energy data...")
        df_clean = df.copy()
        
        # Remove negative values (errors in measurement)
        df_clean[df_clean < 0] = np.nan
        
        # Remove unrealistic high values (>10 kWh in 30 min is ~20 kW power)
        df_clean[df_clean > 10] = np.nan
        
        # Forward fill small gaps (up to 2 hours)
        df_clean = df_clean.fillna(method='ffill', limit=4)
        
        # Backward fill remaining
        df_clean = df_clean.fillna(method='bfill', limit=4)
        
        # For remaining NaN, use column mean
        df_clean = df_clean.fillna(df_clean.mean())
        
        missing_after = df_clean.isna().sum().sum()
        print(f"  Missing values after cleaning: {missing_after}")
        
        return df_clean
    
    def clean_weather_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean weather data
        
        Args:
            df: Raw weather DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        print("\nCleaning weather data...")
        df_clean = df.copy()
        
        # Interpolate missing values (weather changes gradually)
        df_clean = df_clean.interpolate(method='linear', limit_direction='both')
        
        missing_after = df_clean.isna().sum().sum()
        print(f"  Missing values after cleaning: {missing_after}")
        
        return df_clean
    
    def resample_weather(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Resample weather data to match energy data frequency
        
        Args:
            df: Hourly weather DataFrame
            
        Returns:
            Resampled DataFrame at 30-minute intervals
        """
        print(f"\nResampling weather data from 1H to {self.target_freq}...")
        
        # Use linear interpolation for continuous variables
        df_resampled = df.resample(self.target_freq).interpolate(method='linear')
        
        print(f"  Shape after resampling: {df_resampled.shape}")
        
        return df_resampled
    
    def aggregate_energy(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate household energy to total consumption
        
        Args:
            df: Energy DataFrame with multiple households
            
        Returns:
            DataFrame with total consumption column
        """
        print("\nAggregating household energy consumption...")
        
        # Sum across all households for each timestamp
        df_agg = pd.DataFrame({
            'total_consumption': df.sum(axis=1)
        })
        
        # Also keep mean for analysis
        df_agg['mean_consumption'] = df.mean(axis=1)
        df_agg['std_consumption'] = df.std(axis=1)
        
        print(f"  Total consumption range: {df_agg['total_consumption'].min():.2f} to "
              f"{df_agg['total_consumption'].max():.2f} kWh")
        
        return df_agg
    
    def merge_datasets(self, energy_df: pd.DataFrame, 
                      weather_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge energy and weather data on timestamp
        
        Args:
            energy_df: Energy consumption DataFrame
            weather_df: Weather DataFrame (already resampled)
            
        Returns:
            Merged DataFrame
        """
        print("\nMerging energy and weather data...")
        
        # Merge on index (timestamp)
        df_merged = energy_df.join(weather_df, how='inner')
        
        print(f"  Merged dataset shape: {df_merged.shape}")
        print(f"  Date range: {df_merged.index.min()} to {df_merged.index.max()}")
        
        return df_merged
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features
        
        Args:
            df: DataFrame with datetime index
            
        Returns:
            DataFrame with added temporal features
        """
        print("\nCreating temporal features...")
        df_features = df.copy()
        
        # Basic temporal features
        df_features['hour'] = df_features.index.hour
        df_features['day_of_week'] = df_features.index.dayofweek
        df_features['month'] = df_features.index.month
        df_features['day_of_year'] = df_features.index.dayofyear
        
        # Binary features
        df_features['is_weekend'] = (df_features['day_of_week'] >= 5).astype(int)
        
        # Cyclical encoding for hour (captures similarity between 23:00 and 00:00)
        df_features['hour_sin'] = np.sin(2 * np.pi * df_features['hour'] / 24)
        df_features['hour_cos'] = np.cos(2 * np.pi * df_features['hour'] / 24)
        
        # Cyclical encoding for day of week
        df_features['dow_sin'] = np.sin(2 * np.pi * df_features['day_of_week'] / 7)
        df_features['dow_cos'] = np.cos(2 * np.pi * df_features['day_of_week'] / 7)
        
        # Cyclical encoding for month
        df_features['month_sin'] = np.sin(2 * np.pi * df_features['month'] / 12)
        df_features['month_cos'] = np.cos(2 * np.pi * df_features['month'] / 12)
        
        print(f"  Added {len(df_features.columns) - len(df.columns)} temporal features")
        
        return df_features
    
    def create_lag_features(self, df: pd.DataFrame, target_col: str,
                           lags: List[int] = [1, 2, 24, 48]) -> pd.DataFrame:
        """
        Create lagged features for target variable
        
        Args:
            df: DataFrame with target column
            target_col: Name of target column
            lags: List of lag periods (in number of time steps)
            
        Returns:
            DataFrame with lag features
        """
        print(f"\nCreating lag features for '{target_col}'...")
        df_lags = df.copy()
        
        for lag in lags:
            df_lags[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        
        # Rolling statistics
        for window in [24, 48]:  # 12 hours, 24 hours
            df_lags[f'{target_col}_rolling_mean_{window}'] = (
                df[target_col].rolling(window=window).mean()
            )
            df_lags[f'{target_col}_rolling_std_{window}'] = (
                df[target_col].rolling(window=window).std()
            )
        
        # Drop rows with NaN from lag features
        rows_before = len(df_lags)
        df_lags = df_lags.dropna()
        rows_after = len(df_lags)
        
        print(f"  Created lag features for lags: {lags}")
        print(f"  Dropped {rows_before - rows_after} rows with NaN")
        
        return df_lags
    
    def normalize_features(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                          test_df: pd.DataFrame, 
                          exclude_cols: List[str] = None) -> Tuple:
        """
        Normalize features using StandardScaler
        Fit on training data only to prevent data leakage
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            test_df: Test DataFrame
            exclude_cols: Columns to exclude from normalization
            
        Returns:
            Tuple of (normalized_train, normalized_val, normalized_test, scaler)
        """
        print("\nNormalizing features...")
        
        if exclude_cols is None:
            exclude_cols = []
        
        # Select columns to normalize (numeric only, excluding specified)
        cols_to_normalize = [col for col in train_df.select_dtypes(include=[np.number]).columns
                            if col not in exclude_cols]
        
        # Fit scaler on training data
        self.scaler.fit(train_df[cols_to_normalize])
        
        # Transform all sets
        train_normalized = train_df.copy()
        val_normalized = val_df.copy()
        test_normalized = test_df.copy()
        
        train_normalized[cols_to_normalize] = self.scaler.transform(train_df[cols_to_normalize])
        val_normalized[cols_to_normalize] = self.scaler.transform(val_df[cols_to_normalize])
        test_normalized[cols_to_normalize] = self.scaler.transform(test_df[cols_to_normalize])
        
        print(f"  Normalized {len(cols_to_normalize)} features")
        
        return train_normalized, val_normalized, test_normalized, self.scaler
