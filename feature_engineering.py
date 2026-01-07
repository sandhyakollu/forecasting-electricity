"""
Feature Engineering Module

Creates lag features, rolling statistics, and cyclical encodings
for energy demand forecasting.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Creates time-series features for energy demand forecasting.
    
    Features created:
    - Lag features (past consumption values)
    - Rolling statistics (mean, std, min, max)
    - Cyclical encodings (already present from preprocessing)
    - Interaction features (temperature × hour, etc.)
    """
    
    def __init__(self, lag_periods: List[int] = None, rolling_windows: List[int] = None):
        """
        Initialize feature engineer.
        
        Args:
            lag_periods: List of lag periods (e.g., [1, 2, 24, 48])
            rolling_windows: List of rolling window sizes (e.g., [3, 6, 12, 24])
        """
        self.lag_periods = lag_periods or [1, 2, 24, 48]  # 30min, 1hr, 12hr, 24hr ago
        self.rolling_windows = rolling_windows or [3, 6, 12, 24]  # 1.5hr, 3hr, 6hr, 12hr
        self.feature_names = []
        
    def create_lag_features(self, df: pd.DataFrame, target_col: str = 'energy_kwh') -> pd.DataFrame:
        """
        Create lag features for the target variable.
        
        Args:
            df: Input dataframe with datetime index
            target_col: Name of target column to create lags for
            
        Returns:
            DataFrame with lag features added
        """
        print(f"\nCreating lag features for {target_col}...")
        df = df.copy()
        
        for lag in self.lag_periods:
            col_name = f'{target_col}_lag_{lag}'
            df[col_name] = df[target_col].shift(lag)
            self.feature_names.append(col_name)
            
        lag_features_created = len(self.lag_periods)
        print(f"  [+] Created {lag_features_created} lag features: {self.lag_periods}")
        
        return df
    
    def create_rolling_features(self, df: pd.DataFrame, target_col: str = 'energy_kwh') -> pd.DataFrame:
        """
        Create rolling statistics features.
        
        Args:
            df: Input dataframe with datetime index
            target_col: Name of target column to create rolling stats for
            
        Returns:
            DataFrame with rolling features added
        """
        print(f"\nCreating rolling statistics for {target_col}...")
        df = df.copy()
        
        for window in self.rolling_windows:
            # Rolling mean
            col_name = f'{target_col}_rolling_mean_{window}'
            df[col_name] = df[target_col].rolling(window=window, min_periods=1).mean()
            self.feature_names.append(col_name)
            
            # Rolling std
            col_name = f'{target_col}_rolling_std_{window}'
            df[col_name] = df[target_col].rolling(window=window, min_periods=1).std()
            self.feature_names.append(col_name)
            
            # Rolling min
            col_name = f'{target_col}_rolling_min_{window}'
            df[col_name] = df[target_col].rolling(window=window, min_periods=1).min()
            self.feature_names.append(col_name)
            
            # Rolling max
            col_name = f'{target_col}_rolling_max_{window}'
            df[col_name] = df[target_col].rolling(window=window, min_periods=1).max()
            self.feature_names.append(col_name)
        
        rolling_features_created = len(self.rolling_windows) * 4
        print(f"  [+] Created {rolling_features_created} rolling features (mean, std, min, max)")
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between weather and temporal variables.
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with interaction features added
        """
        print("\nCreating interaction features...")
        df = df.copy()
        
        # Temperature × Hour interaction
        if 'temperature_2m' in df.columns and 'hour' in df.columns:
            df['temp_hour_interaction'] = df['temperature_2m'] * df['hour']
            self.feature_names.append('temp_hour_interaction')
        
        # Temperature × Day of Week interaction
        if 'temperature_2m' in df.columns and 'dayofweek' in df.columns:
            df['temp_dayofweek_interaction'] = df['temperature_2m'] * df['dayofweek']
            self.feature_names.append('temp_dayofweek_interaction')
        
        # Humidity × Temperature interaction
        if 'relative_humidity_2m' in df.columns and 'temperature_2m' in df.columns:
            df['humidity_temp_interaction'] = df['relative_humidity_2m'] * df['temperature_2m']
            self.feature_names.append('humidity_temp_interaction')
        
        # Weekend flag
        if 'dayofweek' in df.columns:
            df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
            self.feature_names.append('is_weekend')
        
        # Peak hours flag (7-9 AM and 5-8 PM)
        if 'hour' in df.columns:
            df['is_peak_hour'] = ((df['hour'] >= 7) & (df['hour'] <= 9) | 
                                  (df['hour'] >= 17) & (df['hour'] <= 20)).astype(int)
            self.feature_names.append('is_peak_hour')
        
        interaction_features_created = len([f for f in self.feature_names if f not in df.columns or 
                                           'interaction' in f or 'is_' in f])
        print(f"  [+] Created {interaction_features_created} interaction features")
        
        return df
    
    def create_all_features(self, df: pd.DataFrame, target_col: str = 'energy_kwh') -> pd.DataFrame:
        """
        Create all features in one step.
        
        Args:
            df: Input dataframe
            target_col: Name of target column
            
        Returns:
            DataFrame with all features added
        """
        print("\n" + "="*60)
        print("FEATURE ENGINEERING")
        print("="*60)
        
        # Reset feature names
        self.feature_names = []
        
        # Create features
        df = self.create_lag_features(df, target_col)
        df = self.create_rolling_features(df, target_col)
        df = self.create_interaction_features(df)
        
        # Drop rows with NaN values created by lag/rolling features
        initial_rows = len(df)
        df = df.dropna()
        rows_dropped = initial_rows - len(df)
        
        print(f"\n  [+] Total features created: {len(self.feature_names)}")
        print(f"  [+] Rows after removing NaN: {len(df)} (dropped {rows_dropped})")
        print(f"  [+] Final shape: {df.shape}")
        
        return df
    
    def get_feature_importance(self, df: pd.DataFrame, target_col: str = 'energy_kwh', 
                               top_n: int = 20) -> pd.DataFrame:
        """
        Calculate feature importance using correlation analysis.
        
        Args:
            df: Dataframe with features
            target_col: Target column name
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance scores
        """
        print("\nCalculating feature importance...")
        
        # Get correlation with target
        correlations = df.corr()[target_col].abs().sort_values(ascending=False)
        
        # Remove target itself
        correlations = correlations[correlations.index != target_col]
        
        # Create importance dataframe
        importance_df = pd.DataFrame({
            'feature': correlations.head(top_n).index,
            'importance': correlations.head(top_n).values
        })
        
        print(f"  [+] Top {top_n} most important features identified")
        
        return importance_df
    
    def get_feature_summary(self, df: pd.DataFrame) -> dict:
        """
        Get summary statistics of created features.
        
        Args:
            df: Dataframe with features
            
        Returns:
            Dictionary with feature summary
        """
        lag_features = [f for f in self.feature_names if 'lag' in f]
        rolling_features = [f for f in self.feature_names if 'rolling' in f]
        interaction_features = [f for f in self.feature_names if 'interaction' in f or 'is_' in f]
        
        summary = {
            'total_features': len(self.feature_names),
            'lag_features': len(lag_features),
            'rolling_features': len(rolling_features),
            'interaction_features': len(interaction_features),
            'feature_list': self.feature_names,
            'dataframe_shape': df.shape
        }
        
        return summary
