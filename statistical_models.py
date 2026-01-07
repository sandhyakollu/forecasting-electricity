"""
Statistical Baseline Models for Time Series Forecasting

Implements simple baseline models:
- Naive (Persistence)
- Moving Average
- Exponential Smoothing
- ARIMA
"""

import numpy as np
import pandas as pd
from typing import Tuple
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')


class BaseForecaster:
    """Base class for all forecasters."""
    
    def __init__(self):
        """Initialize forecaster."""
        self.model = None
        self.is_fitted = False
    
    def fit(self, train_data: pd.Series):
        """Fit model on training data."""
        raise NotImplementedError
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """Make predictions."""
        raise NotImplementedError
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """
        Calculate evaluation metrics.
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            Dictionary with RMSE, MAE, MAPE
        """
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mae = np.mean(np.abs(y_true - y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }


class NaiveForecaster(BaseForecaster):
    """
    Naive forecasting (Persistence model).
    Predicts the last observed value.
    """
    
    def __init__(self):
        """Initialize naive forecaster."""
        super().__init__()
        self.last_value = None
    
    def fit(self, train_data: pd.Series):
        """
        Fit naive model.
        
        Args:
            train_data: Training time series
        """
        self.last_value = train_data.iloc[-1]
        self.is_fitted = True
        return self
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """
        Predict next values.
        
        Args:
            steps: Number of steps ahead to forecast
            
        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        return np.array([self.last_value] * steps)


class MovingAverageForecaster(BaseForecaster):
    """
    Moving Average forecaster.
    Predicts the average of the last n observations.
    """
    
    def __init__(self, window: int = 24):
        """
        Initialize moving average forecaster.
        
        Args:
            window: Number of periods to average (default: 24 = 12 hours)
        """
        super().__init__()
        self.window = window
        self.recent_values = None
    
    def fit(self, train_data: pd.Series):
        """
        Fit moving average model.
        
        Args:
            train_data: Training time series
        """
        self.recent_values = train_data.iloc[-self.window:].values
        self.is_fitted = True
        return self
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """
        Predict next values.
        
        Args:
            steps: Number of steps ahead to forecast
            
        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        prediction = np.mean(self.recent_values)
        return np.array([prediction] * steps)


class ExponentialSmoothingForecaster(BaseForecaster):
    """
    Exponential Smoothing forecaster.
    Uses Holt-Winters seasonal exponential smoothing.
    """
    
    def __init__(self, seasonal_periods: int = 48, trend: str = 'add', seasonal: str = 'add'):
        """
        Initialize exponential smoothing forecaster.
        
        Args:
            seasonal_periods: Number of periods in seasonal cycle (default: 48 = 24 hours)
            trend: Type of trend component ('add', 'mul', or None)
            seasonal: Type of seasonal component ('add', 'mul', or None)
        """
        super().__init__()
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal
        self.fitted_model = None
    
    def fit(self, train_data: pd.Series):
        """
        Fit exponential smoothing model.
        
        Args:
            train_data: Training time series
        """
        try:
            self.model = ExponentialSmoothing(
                train_data,
                seasonal_periods=self.seasonal_periods,
                trend=self.trend,
                seasonal=self.seasonal
            )
            self.fitted_model = self.model.fit(optimized=True)
            self.is_fitted = True
        except Exception as e:
            print(f"Warning: Exponential Smoothing failed to fit: {e}")
            print("Falling back to simpler model without seasonal component")
            self.model = ExponentialSmoothing(
                train_data,
                trend=self.trend,
                seasonal=None
            )
            self.fitted_model = self.model.fit(optimized=True)
            self.is_fitted = True
        
        return self
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """
        Predict next values.
        
        Args:
            steps: Number of steps ahead to forecast
            
        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        predictions = self.fitted_model.forecast(steps=steps)
        return predictions.values if isinstance(predictions, pd.Series) else predictions


class ARIMAForecaster(BaseForecaster):
    """
    ARIMA forecaster.
    AutoRegressive Integrated Moving Average model.
    """
    
    def __init__(self, order: Tuple[int, int, int] = (1, 0, 1)):
        """
        Initialize ARIMA forecaster.
        
        Args:
            order: ARIMA order (p, d, q)
                p: Number of autoregressive terms
                d: Degree of differencing
                q: Number of moving average terms
        """
        super().__init__()
        self.order = order
        self.fitted_model = None
    
    def fit(self, train_data: pd.Series):
        """
        Fit ARIMA model.
        
        Args:
            train_data: Training time series
        """
        try:
            self.model = ARIMA(train_data, order=self.order)
            self.fitted_model = self.model.fit()
            self.is_fitted = True
        except Exception as e:
            print(f"Warning: ARIMA {self.order} failed to fit: {e}")
            print("Falling back to simpler ARIMA(1,0,0)")
            self.order = (1, 0, 0)
            self.model = ARIMA(train_data, order=self.order)
            self.fitted_model = self.model.fit()
            self.is_fitted = True
        
        return self
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """
        Predict next values.
        
        Args:
            steps: Number of steps ahead to forecast
            
        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        predictions = self.fitted_model.forecast(steps=steps)
        return predictions.values if isinstance(predictions, pd.Series) else predictions


def evaluate_baseline_models(train_data: pd.Series, test_data: pd.Series) -> pd.DataFrame:
    """
    Evaluate all baseline models on test data.
    
    Args:
        train_data: Training time series
        test_data: Test time series
        
    Returns:
        DataFrame with evaluation results for all models
    """
    print("\n" + "="*60)
    print("BASELINE MODEL EVALUATION")
    print("="*60)
    
    models = {
        'Naive': NaiveForecaster(),
        'Moving Average (24)': MovingAverageForecaster(window=24),
        'Exponential Smoothing': ExponentialSmoothingForecaster(seasonal_periods=48),
        'ARIMA(1,0,1)': ARIMAForecaster(order=(1, 0, 1)),
        'ARIMA(2,1,2)': ARIMAForecaster(order=(2, 1, 2))
    }
    
    results = []
    
    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")
        
        try:
            # Fit model
            model.fit(train_data)
            
            # Make predictions
            predictions = model.predict(steps=len(test_data))
            
            # Evaluate
            metrics = model.evaluate(test_data.values, predictions)
            
            results.append({
                'Model': model_name,
                'RMSE': metrics['RMSE'],
                'MAE': metrics['MAE'],
                'MAPE': metrics['MAPE']
            })
            
            print(f"  [+] RMSE: {metrics['RMSE']:.4f}")
            print(f"  [+] MAE: {metrics['MAE']:.4f}")
            print(f"  [+] MAPE: {metrics['MAPE']:.2f}%")
            
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            results.append({
                'Model': model_name,
                'RMSE': np.nan,
                'MAE': np.nan,
                'MAPE': np.nan
            })
    
    results_df = pd.DataFrame(results).sort_values('RMSE')
    
    print("\n" + "="*60)
    print("BASELINE RESULTS SUMMARY")
    print("="*60)
    print(results_df.to_string(index=False))
    
    return results_df
