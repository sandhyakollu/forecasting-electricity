"""
Deep Learning Models for Energy Demand Forecasting

Implements:
- LSTM (Long Short-Term Memory)
- GRU (Gated Recurrent Unit)  
- CNN-LSTM (Hybrid architecture)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import numpy as np
from typing import Dict, Tuple, List
import os


class LSTMModel:
    """
    Long Short-Term Memory (LSTM) model for time series forecasting.
    
    LSTM is excellent at capturing long-term dependencies in sequential data.
    """
    
    def __init__(self, input_shape: Tuple[int, int], config: Dict):
        """
        Initialize LSTM model.
        
        Args:
            input_shape: (timesteps, features)
            config: Dictionary with hyperparameters (units, dropout, learning_rate)
        """
        self.input_shape = input_shape
        self.config = config
        self.model = None
        self.history = None
        
    def build(self):
        """Build LSTM architecture."""
        model = models.Sequential(name='LSTM_Model')
        
        # First LSTM layer (return sequences for stacking)
        model.add(layers.LSTM(
            units=self.config['units'][0],
            return_sequences=True,
            input_shape=self.input_shape,
            name='lstm_1'
        ))
        model.add(layers.Dropout(self.config['dropout'], name='dropout_1'))
        
        # Second LSTM layer
        model.add(layers.LSTM(
            units=self.config['units'][1],
            return_sequences=False,
            name='lstm_2'
        ))
        model.add(layers.Dropout(self.config['dropout'], name='dropout_2'))
        
        # Dense output layer
        model.add(layers.Dense(1, name='output'))
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config['learning_rate']),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        self.model = model
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              model_path: str) -> Dict:
        """
        Train the LSTM model.
        
        Args:
            X_train: Training sequences
            y_train: Training targets
            X_val: Validation sequences
            y_val: Validation targets
            model_path: Path to save best model
            
        Returns:
            Training history dictionary
        """
        if self.model is None:
            self.build()
        
        # Callbacks
        model_callbacks = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config['patience'],
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath=model_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Train
        print(f"\nTraining LSTM model...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            callbacks=model_callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate model performance."""
        loss, mae, mape = self.model.evaluate(X, y, verbose=0)
        rmse = np.sqrt(loss)
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
    
    def get_summary(self):
        """Print model summary."""
        return self.model.summary()


class GRUModel:
    """
    Gated Recurrent Unit (GRU) model for time series forecasting.
    
    GRU is similar to LSTM but with simpler architecture and faster training.
    """
    
    def __init__(self, input_shape: Tuple[int, int], config: Dict):
        """
        Initialize GRU model.
        
        Args:
            input_shape: (timesteps, features)
            config: Dictionary with hyperparameters
        """
        self.input_shape = input_shape
        self.config = config
        self.model = None
        self.history = None
        
    def build(self):
        """Build GRU architecture."""
        model = models.Sequential(name='GRU_Model')
        
        # First GRU layer
        model.add(layers.GRU(
            units=self.config['units'][0],
            return_sequences=True,
            input_shape=self.input_shape,
            name='gru_1'
        ))
        model.add(layers.Dropout(self.config['dropout'], name='dropout_1'))
        
        # Second GRU layer
        model.add(layers.GRU(
            units=self.config['units'][1],
            return_sequences=False,
            name='gru_2'
        ))
        model.add(layers.Dropout(self.config['dropout'], name='dropout_2'))
        
        # Dense output layer
        model.add(layers.Dense(1, name='output'))
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config['learning_rate']),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        self.model = model
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              model_path: str) -> Dict:
        """Train the GRU model."""
        if self.model is None:
            self.build()
        
        model_callbacks = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config['patience'],
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath=model_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        print(f"\nTraining GRU model...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            callbacks=model_callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate model performance."""
        loss, mae, mape = self.model.evaluate(X, y, verbose=0)
        rmse = np.sqrt(loss)
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
    
    def get_summary(self):
        """Print model summary."""
        return self.model.summary()


class CNNLSTMModel:
    """
    CNN-LSTM hybrid model for time series forecasting.
    
    CNN layers extract local patterns, LSTM captures temporal dependencies.
    """
    
    def __init__(self, input_shape: Tuple[int, int], config: Dict):
        """
        Initialize CNN-LSTM model.
        
        Args:
            input_shape: (timesteps, features)
            config: Dictionary with hyperparameters
        """
        self.input_shape = input_shape
        self.config = config
        self.model = None
        self.history = None
        
    def build(self):
        """Build CNN-LSTM architecture."""
        model = models.Sequential(name='CNN_LSTM_Model')
        
        # First CNN layer
        model.add(layers.Conv1D(
            filters=self.config['cnn_filters'][0],
            kernel_size=self.config['kernel_size'],
            activation='relu',
            padding='same',
            input_shape=self.input_shape,
            name='conv1d_1'
        ))
        model.add(layers.MaxPooling1D(pool_size=2, name='maxpool_1'))
        model.add(layers.Dropout(self.config['dropout'], name='dropout_1'))
        
        # Second CNN layer
        model.add(layers.Conv1D(
            filters=self.config['cnn_filters'][1],
            kernel_size=self.config['kernel_size'],
            activation='relu',
            padding='same',
            name='conv1d_2'
        ))
        model.add(layers.MaxPooling1D(pool_size=2, name='maxpool_2'))
        model.add(layers.Dropout(self.config['dropout'], name='dropout_2'))
        
        # LSTM layer
        model.add(layers.LSTM(
            units=self.config['lstm_units'],
            return_sequences=False,
            name='lstm'
        ))
        model.add(layers.Dropout(self.config['dropout'], name='dropout_3'))
        
        # Dense output layer
        model.add(layers.Dense(1, name='output'))
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config['learning_rate']),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        self.model = model
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              model_path: str) -> Dict:
        """Train the CNN-LSTM model."""
        if self.model is None:
            self.build()
        
        model_callbacks = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config['patience'],
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath=model_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        print(f"\nTraining CNN-LSTM model...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            callbacks=model_callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate model performance."""
        loss, mae, mape = self.model.evaluate(X, y, verbose=0)
        rmse = np.sqrt(loss)
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
    
    def get_summary(self):
        """Print model summary."""
        return self.model.summary()


def load_model(model_path: str) -> keras.Model:
    """
    Load a saved Keras model.
    
    Args:
        model_path: Path to saved model
        
    Returns:
        Loaded Keras model
    """
    return keras.models.load_model(model_path)
