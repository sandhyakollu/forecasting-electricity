"""
Configuration file for the energy forecasting project
Contains all hyperparameters and file paths
"""

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
RESULTS_DIR = OUTPUTS_DIR / "results"
SEQUENCES_DIR = PROCESSED_DATA_DIR / "sequences"

# Data files
ENERGY_DATA_FILE = RAW_DATA_DIR / "LCL_2013.csv"
WEATHER_DATA_FILE = RAW_DATA_DIR / "open-meteo-51.49N0.16W16m.csv"

# Data processing parameters
ENERGY_FREQ = "30T"  # 30-minute intervals
WEATHER_FREQ = "1H"  # Hourly data
TARGET_FREQ = "30T"  # Resample to 30 minutes

# Feature engineering
TEMPORAL_FEATURES = ['hour', 'day_of_week', 'month', 'is_weekend']
WEATHER_FEATURES = ['temperature_2m (°C)', 'relative_humidity_2m (%)', 
                    'wind_speed_10m (km/h)', 'precipitation (mm)']

# Time series modeling
LOOKBACK_HOURS = 24  # Use past 24 hours for prediction
FORECAST_HORIZON = 1  # Predict 1 step ahead (30 minutes)
TRAIN_SPLIT = 0.7  # 70% training data
VAL_SPLIT = 0.15  # 15% validation data
TEST_SPLIT = 0.15  # 15% test data

# Model hyperparameters
LSTM_PARAMS = {
    'units': [64, 32],
    'dropout': 0.2,
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 50,
    'patience': 10
}

GRU_PARAMS = {
    'units': [64, 32],
    'dropout': 0.2,
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 50,
    'patience': 10
}

CNN_LSTM_PARAMS = {
    'cnn_filters': [64, 32],
    'kernel_size': 3,
    'lstm_units': 32,
    'dropout': 0.2,
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 50,
    'patience': 10
}

# Random seed for reproducibility
RANDOM_SEED = 42

# Visualization settings
FIGURE_SIZE = (12, 6)
PLOT_STYLE = 'seaborn-v0_8-darkgrid'
