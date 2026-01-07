"""
Data loading module for energy and weather datasets
Handles reading raw CSV files and basic data structure validation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """Load and perform initial validation of energy and weather data"""
    
    def __init__(self, energy_file: Path, weather_file: Path):
        """
        Initialize data loader
        
        Args:
            energy_file: Path to energy consumption CSV
            weather_file: Path to weather data CSV
        """
        self.energy_file = energy_file
        self.weather_file = weather_file
        
    def load_energy_data(self, sample_households: int = None) -> pd.DataFrame:
        """
        Load smart meter energy consumption data
        
        Args:
            sample_households: Number of households to sample (None = all)
            
        Returns:
            DataFrame with timestamp index and household energy readings
        """
        print("Loading energy consumption data...")
        
        # Read first few rows to get column count
        sample = pd.read_csv(self.energy_file, nrows=5)
        total_cols = len(sample.columns)
        
        # Determine which columns to load
        if sample_households is not None and sample_households < total_cols - 1:
            # Load timestamp + specified number of households
            usecols = [0] + list(range(1, sample_households + 1))
            print(f"Sampling {sample_households} households from {total_cols - 1} available")
        else:
            usecols = None
            print(f"Loading all {total_cols - 1} households")
        
        # Load data with proper datetime parsing
        df = pd.read_csv(
            self.energy_file,
            parse_dates=[0],
            index_col=0,
            na_values=['', ' ', 'NA'],
            usecols=usecols
        )
        
        # Clean column names (remove extra spaces)
        df.columns = df.columns.str.strip()
        
        print(f"Loaded energy data: {df.shape[0]} timestamps × {df.shape[1]} households")
        print(f"Date range: {df.index.min()} to {df.index.max()}")
        
        return df
    
    def load_weather_data(self) -> pd.DataFrame:
        """
        Load weather data from Open-Meteo
        
        Returns:
            DataFrame with timestamp index and weather features
        """
        print("\nLoading weather data...")
        
        # Skip the metadata rows (first 2 rows)
        df = pd.read_csv(
            self.weather_file,
            skiprows=2,
            parse_dates=['time'],
            index_col='time'
        )
        
        print(f"Loaded weather data: {df.shape[0]} timestamps × {df.shape[1]} features")
        print(f"Date range: {df.index.min()} to {df.index.max()}")
        print(f"Features: {list(df.columns)}")
        
        return df
    
    def get_data_summary(self, energy_df: pd.DataFrame, 
                        weather_df: pd.DataFrame) -> dict:
        """
        Generate summary statistics for both datasets
        
        Args:
            energy_df: Energy consumption DataFrame
            weather_df: Weather DataFrame
            
        Returns:
            Dictionary with summary information
        """
        summary = {
            'energy': {
                'n_records': len(energy_df),
                'n_households': len(energy_df.columns),
                'date_range': (energy_df.index.min(), energy_df.index.max()),
                'frequency': pd.infer_freq(energy_df.index[:100]),
                'missing_pct': (energy_df.isna().sum().sum() / energy_df.size) * 100,
                'mean_consumption': energy_df.mean().mean(),
                'std_consumption': energy_df.std().mean()
            },
            'weather': {
                'n_records': len(weather_df),
                'n_features': len(weather_df.columns),
                'date_range': (weather_df.index.min(), weather_df.index.max()),
                'frequency': pd.infer_freq(weather_df.index[:100]),
                'missing_pct': (weather_df.isna().sum().sum() / weather_df.size) * 100,
                'temp_range': (weather_df['temperature_2m (°C)'].min(), 
                              weather_df['temperature_2m (°C)'].max())
            }
        }
        
        return summary
    
    def print_summary(self, summary: dict):
        """Print formatted data summary"""
        print("\n" + "="*60)
        print("DATA SUMMARY")
        print("="*60)
        
        print("\nENERGY DATA:")
        print(f"  Records: {summary['energy']['n_records']:,}")
        print(f"  Households: {summary['energy']['n_households']:,}")
        print(f"  Frequency: {summary['energy']['frequency']}")
        print(f"  Missing data: {summary['energy']['missing_pct']:.2f}%")
        print(f"  Mean consumption: {summary['energy']['mean_consumption']:.3f} kWh")
        print(f"  Std consumption: {summary['energy']['std_consumption']:.3f} kWh")
        
        print("\nWEATHER DATA:")
        print(f"  Records: {summary['weather']['n_records']:,}")
        print(f"  Features: {summary['weather']['n_features']}")
        print(f"  Frequency: {summary['weather']['frequency']}")
        print(f"  Missing data: {summary['weather']['missing_pct']:.2f}%")
        print(f"  Temperature range: {summary['weather']['temp_range'][0]:.1f}°C to "
              f"{summary['weather']['temp_range'][1]:.1f}°C")
        
        print("="*60)
