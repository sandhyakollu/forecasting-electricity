"""
Sequence Generator for Deep Learning Models

Creates sliding window sequences for LSTM, GRU, and CNN-LSTM models.
Handles train/val/test splitting with proper chronological ordering.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
from sklearn.preprocessing import StandardScaler
import pickle


class SequenceGenerator:
    """
    Generates sequences for time series forecasting with deep learning models.
    
    Creates sequences using a sliding window approach:
    - Input: lookback_window timesteps
    - Output: forecast_horizon timesteps ahead
    """
    
    def __init__(self, lookback_window: int = 24, forecast_horizon: int = 1):
        """
        Initialize sequence generator.
        
        Args:
            lookback_window: Number of past timesteps to use (default: 24 = 12 hours)
            forecast_horizon: Number of future timesteps to predict (default: 1)
        """
        self.lookback_window = lookback_window
        self.forecast_horizon = forecast_horizon
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.target_column = None
        
    def create_sequences(self, data: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences using sliding window approach.
        
        Args:
            data: Feature array of shape (n_samples, n_features)
            target: Target array of shape (n_samples,)
            
        Returns:
            X: Sequences of shape (n_sequences, lookback_window, n_features)
            y: Targets of shape (n_sequences,)
        """
        X, y = [], []
        
        for i in range(len(data) - self.lookback_window - self.forecast_horizon + 1):
            # Get sequence of features
            X.append(data[i:(i + self.lookback_window)])
            # Get target value (forecast_horizon steps ahead)
            y.append(target[i + self.lookback_window + self.forecast_horizon - 1])
        
        return np.array(X), np.array(y)
    
    def prepare_data(self, df: pd.DataFrame, target_col: str = 'energy_kwh',
                     train_ratio: float = 0.7, val_ratio: float = 0.15,
                     test_ratio: float = 0.15) -> dict:
        """
        Prepare data for deep learning: split, scale, and create sequences.
        
        Args:
            df: Input dataframe with datetime index
            target_col: Name of target column
            train_ratio: Proportion of data for training (default: 0.7)
            val_ratio: Proportion of data for validation (default: 0.15)
            test_ratio: Proportion of data for testing (default: 0.15)
            
        Returns:
            Dictionary containing train/val/test sequences and metadata
        """
        print("\n" + "="*60)
        print("SEQUENCE PREPARATION FOR DEEP LEARNING")
        print("="*60)
        
        # Validate ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Train, val, and test ratios must sum to 1.0"
        
        # Store column information
        self.target_column = target_col
        self.feature_columns = [col for col in df.columns if col != target_col]
        
        # Get feature matrix and target vector
        features = df[self.feature_columns].values
        target = df[target_col].values
        
        # Calculate split indices (chronological split - important for time series!)
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        # Split data chronologically
        train_features = features[:train_end]
        train_target = target[:train_end]
        
        val_features = features[train_end:val_end]
        val_target = target[train_end:val_end]
        
        test_features = features[val_end:]
        test_target = target[val_end:]
        
        print(f"\nData Split (Chronological):")
        print(f"  Train: {len(train_features)} samples ({train_ratio*100:.1f}%)")
        print(f"  Val:   {len(val_features)} samples ({val_ratio*100:.1f}%)")
        print(f"  Test:  {len(test_features)} samples ({test_ratio*100:.1f}%)")
        
        # Fit scaler on training data only (prevent data leakage!)
        print("\nNormalizing features...")
        self.scaler.fit(train_features)
        
        train_features_scaled = self.scaler.transform(train_features)
        val_features_scaled = self.scaler.transform(val_features)
        test_features_scaled = self.scaler.transform(test_features)
        
        print(f"  [+] Features normalized using StandardScaler (fit on train only)")
        
        # Create sequences
        print(f"\nCreating sequences (lookback={self.lookback_window}, horizon={self.forecast_horizon})...")
        
        X_train, y_train = self.create_sequences(train_features_scaled, train_target)
        X_val, y_val = self.create_sequences(val_features_scaled, val_target)
        X_test, y_test = self.create_sequences(test_features_scaled, test_target)
        
        print(f"  [+] Train sequences: {X_train.shape} -> {y_train.shape}")
        print(f"  [+] Val sequences:   {X_val.shape} -> {y_val.shape}")
        print(f"  [+] Test sequences:  {X_test.shape} -> {y_test.shape}")
        
        # Prepare output dictionary
        data_dict = {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'train_dates': df.index[:train_end],
            'val_dates': df.index[train_end:val_end],
            'test_dates': df.index[val_end:],
            'lookback_window': self.lookback_window,
            'forecast_horizon': self.forecast_horizon,
            'n_features': X_train.shape[2]
        }
        
        print(f"\n[+] Data preparation complete!")
        print(f"  Input shape: ({self.lookback_window}, {data_dict['n_features']}) features")
        print(f"  Output shape: scalar (energy consumption)")
        
        return data_dict
    
    def save_sequences(self, data_dict: dict, filepath: str):
        """
        Save prepared sequences to disk.
        
        Args:
            data_dict: Dictionary returned by prepare_data()
            filepath: Path to save file (.pkl)
        """
        print(f"\nSaving sequences to {filepath}...")
        with open(filepath, 'wb') as f:
            pickle.dump(data_dict, f)
        print("  [+] Sequences saved successfully")
    
    def load_sequences(self, filepath: str) -> dict:
        """
        Load prepared sequences from disk.
        
        Args:
            filepath: Path to saved file (.pkl)
            
        Returns:
            Dictionary with sequences and metadata
        """
        print(f"\nLoading sequences from {filepath}...")
        with open(filepath, 'rb') as f:
            data_dict = pickle.load(f)
        print("  [+] Sequences loaded successfully")
        return data_dict
    
    def get_data_summary(self, data_dict: dict) -> pd.DataFrame:
        """
        Get summary of prepared data.
        
        Args:
            data_dict: Dictionary returned by prepare_data()
            
        Returns:
            DataFrame with summary statistics
        """
        summary = {
            'Dataset': ['Train', 'Validation', 'Test'],
            'Sequences': [
                len(data_dict['X_train']),
                len(data_dict['X_val']),
                len(data_dict['X_test'])
            ],
            'Input Shape': [
                str(data_dict['X_train'].shape[1:]),
                str(data_dict['X_val'].shape[1:]),
                str(data_dict['X_test'].shape[1:])
            ],
            'Target Mean': [
                f"{data_dict['y_train'].mean():.3f}",
                f"{data_dict['y_val'].mean():.3f}",
                f"{data_dict['y_test'].mean():.3f}"
            ],
            'Target Std': [
                f"{data_dict['y_train'].std():.3f}",
                f"{data_dict['y_val'].std():.3f}",
                f"{data_dict['y_test'].std():.3f}"
            ]
        }
        
        return pd.DataFrame(summary)
    
    def inverse_transform_predictions(self, predictions: np.ndarray, 
                                     feature_index: int = 0) -> np.ndarray:
        """
        Inverse transform predictions back to original scale (if needed).
        
        Note: This is only needed if target was also scaled. In our case,
        we only scale features, not the target.
        
        Args:
            predictions: Scaled predictions
            feature_index: Index of target feature in feature matrix
            
        Returns:
            Original scale predictions
        """
        # Since we don't scale the target, just return as is
        return predictions


class BaselineDataPreparator:
    """
    Prepares data for baseline models (ARIMA, Exponential Smoothing, etc.)
    These models don't need sequences but need proper train/val/test splits.
    """
    
    def __init__(self):
        """Initialize baseline data preparator."""
        self.train_data = None
        self.val_data = None
        self.test_data = None
    
    def prepare_data(self, df: pd.DataFrame, target_col: str = 'energy_kwh',
                     train_ratio: float = 0.7, val_ratio: float = 0.15,
                     test_ratio: float = 0.15) -> dict:
        """
        Split data chronologically for baseline models.
        
        Args:
            df: Input dataframe with datetime index
            target_col: Name of target column
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
            
        Returns:
            Dictionary with train/val/test dataframes
        """
        print("\n" + "="*60)
        print("BASELINE DATA PREPARATION")
        print("="*60)
        
        # Calculate split indices
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        # Split chronologically
        self.train_data = df.iloc[:train_end]
        self.val_data = df.iloc[train_end:val_end]
        self.test_data = df.iloc[val_end:]
        
        print(f"\nData Split (Chronological):")
        print(f"  Train: {len(self.train_data)} samples")
        print(f"  Val:   {len(self.val_data)} samples")
        print(f"  Test:  {len(self.test_data)} samples")
        print(f"\n  Train period: {self.train_data.index[0]} to {self.train_data.index[-1]}")
        print(f"  Val period:   {self.val_data.index[0]} to {self.val_data.index[-1]}")
        print(f"  Test period:  {self.test_data.index[0]} to {self.test_data.index[-1]}")
        
        return {
            'train': self.train_data,
            'val': self.val_data,
            'test': self.test_data,
            'target_col': target_col
        }
