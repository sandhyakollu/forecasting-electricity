"""
Main Script - Energy Demand Forecasting with Deep Learning

This script runs the complete analysis pipeline:
1. Data Loading & Quality Checks
2. Exploratory Data Analysis
3. Feature Engineering
4. Baseline Model Evaluation
5. Deep Learning Model Training (LSTM, GRU, CNN-LSTM)
6. Comprehensive Evaluation & Comparison

Usage:
    python main.py
"""

import os
import sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Use non-interactive matplotlib backend
import matplotlib
matplotlib.use('Agg')

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SEQUENCES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    LSTM_PARAMS,
    GRU_PARAMS,
    CNN_LSTM_PARAMS,
    RANDOM_SEED
)
from src.data.data_loader import DataLoader
from src.data.data_quality import DataQualityChecker
from src.data.preprocessing import DataPreprocessor
from src.visualization.eda_plots import EDAVisualizer
from src.features.feature_engineering import FeatureEngineer
from src.features.sequence_generator import SequenceGenerator, BaselineDataPreparator
from src.models.statistical_models import evaluate_baseline_models
from src.models.deep_learning_models import LSTMModel, GRUModel, CNNLSTMModel
from src.models.model_evaluation import ModelEvaluator
from src.models.error_analysis import ErrorAnalyzer

# Set random seeds for reproducibility
np.random.seed(RANDOM_SEED)
import tensorflow as tf
tf.random.set_seed(RANDOM_SEED)


def print_header(title):
    """Print a formatted header."""
    print("\n" + "="*70)
    print(title.center(70))
    print("="*70)


def phase1_data_exploration():
    """Phase 1: Data Loading, Quality Checks, and EDA."""
    print_header("PHASE 1: DATA EXPLORATION & QUALITY ASSESSMENT")
    
    # Step 1: Load Data
    print("\n[STEP 1] Loading raw data...")
    energy_file = os.path.join(RAW_DATA_DIR, 'LCL_2013.csv')
    weather_file = os.path.join(RAW_DATA_DIR, 'open-meteo-51.49N0.16W16m.csv')
    loader = DataLoader(energy_file=energy_file, weather_file=weather_file)
    df_energy = loader.load_energy_data(sample_households=50)
    df_weather = loader.load_weather_data()
    print("Data loaded successfully")
    
    # Step 2: Data Quality Checks
    print("\n[STEP 2] Running data quality checks...")
    quality_checker = DataQualityChecker()
    
    print("\nChecking energy data quality...")
    quality_checker.check_missing_data(df_energy, name='Energy')
    quality_checker.check_outliers(df_energy, name='Energy')
    quality_checker.check_data_ranges(df_energy, name='Energy')
    
    print("\nChecking weather data quality...")
    quality_checker.check_missing_data(df_weather, name='Weather')
    quality_checker.check_outliers(df_weather, name='Weather')
    quality_checker.check_data_ranges(df_weather, name='Weather')
    
    quality_report_text = quality_checker.generate_quality_report()
    quality_report_file = os.path.join(RESULTS_DIR, 'data_quality_report.txt')
    with open(quality_report_file, 'w') as f:
        f.write(quality_report_text)
    print(f"\nQuality report saved to: {quality_report_file}")
    
    # Step 3: Data Preprocessing
    print("\n[STEP 3] Preprocessing and merging data...")
    preprocessor = DataPreprocessor()
    
    df_energy_clean = preprocessor.clean_energy_data(df_energy)
    df_weather_resampled = preprocessor.resample_weather(df_weather)
    df_energy_agg = preprocessor.aggregate_energy(df_energy_clean)
    df_merged = preprocessor.merge_datasets(df_energy_agg, df_weather_resampled)
    df_features = preprocessor.create_temporal_features(df_merged)
    
    processed_file = os.path.join(PROCESSED_DATA_DIR, 'merged_features.csv')
    df_features.to_csv(processed_file)
    print(f"Processed data saved to: {processed_file}")
    
    # Step 4: Exploratory Data Analysis
    print("\n[STEP 4] Generating visualizations...")
    visualizer = EDAVisualizer(save_dir=FIGURES_DIR)
    
    visualizer.plot_time_series(
        df_features, 
        ['total_consumption'], 
        'Energy Consumption Over Time',
        'Consumption (kWh)',
        'timeseries_consumption.png'
    )
    
    visualizer.plot_daily_patterns(
        df_features,
        'total_consumption',
        'daily_patterns.png'
    )
    
    visualizer.plot_distributions(
        df_features,
        ['total_consumption', 'temperature_2m (°C)', 'relative_humidity_2m (%)'],
        'distributions.png'
    )
    
    weather_cols = ['temperature_2m (°C)', 'relative_humidity_2m (%)', 
                    'wind_speed_10m (km/h)', 'precipitation (mm)']
    visualizer.plot_correlation_matrix(
        df_features,
        weather_cols + ['total_consumption'],
        'correlation_matrix.png'
    )
    
    print("\nPhase 1 complete. Visualizations saved to outputs/figures/")
    return df_features


def phase2_feature_engineering(df):
    """Phase 2: Feature Engineering and Baseline Models."""
    print_header("PHASE 2: FEATURE ENGINEERING & BASELINE MODELS")
    
    # Step 1: Feature Engineering
    print("\n[STEP 1] Creating engineered features...")
    feature_engineer = FeatureEngineer(
        lag_periods=[1, 2, 24, 48],
        rolling_windows=[3, 6, 12, 24]
    )
    
    df_features = feature_engineer.create_all_features(df, target_col='total_consumption')
    
    importance_df = feature_engineer.get_feature_importance(df_features, target_col='total_consumption', top_n=20)
    importance_file = os.path.join(RESULTS_DIR, 'feature_importance.csv')
    importance_df.to_csv(importance_file, index=False)
    print(f"\nFeature importance saved to: {importance_file}")
    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10).to_string(index=False))
    
    features_file = os.path.join(PROCESSED_DATA_DIR, 'engineered_features.csv')
    df_features.to_csv(features_file)
    print(f"\nEngineered features saved to: {features_file}")
    
    # Step 2: Prepare sequences for deep learning
    print("\n[STEP 2] Preparing sequences for deep learning...")
    sequence_generator = SequenceGenerator(lookback_window=24, forecast_horizon=1)
    
    data_dict = sequence_generator.prepare_data(
        df_features,
        target_col='total_consumption',
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )
    
    sequences_file = os.path.join(SEQUENCES_DIR, 'dl_sequences.pkl')
    sequence_generator.save_sequences(data_dict, sequences_file)
    print(f"\nSequences saved to: {sequences_file}")
    
    # Step 3: Prepare and evaluate baseline models
    print("\n[STEP 3] Evaluating baseline statistical models...")
    baseline_prep = BaselineDataPreparator()
    baseline_data = baseline_prep.prepare_data(
        df_features,
        target_col='total_consumption',
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )
    
    train_series = baseline_data['train']['total_consumption']
    test_series = baseline_data['test']['total_consumption']
    
    baseline_results = evaluate_baseline_models(train_series, test_series)
    baseline_file = os.path.join(RESULTS_DIR, 'baseline_results.csv')
    baseline_results.to_csv(baseline_file, index=False)
    print(f"\nBaseline results saved to: {baseline_file}")
    
    # Step 4: Visualizations
    print("\n[STEP 4] Creating visualizations...")
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    os.makedirs(FIGURES_DIR, exist_ok=True)
    
    # Feature importance plot
    plt.figure(figsize=(12, 8))
    top_features = importance_df.head(15)
    sns.barplot(data=top_features, y='feature', x='importance', palette='viridis')
    plt.title('Top 15 Most Important Features', fontsize=14, fontweight='bold')
    plt.xlabel('Absolute Correlation', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'feature_importance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Baseline comparison plot
    plt.figure(figsize=(12, 6))
    valid_results = baseline_results.dropna()
    x = np.arange(len(valid_results))
    width = 0.25
    plt.bar(x - width, valid_results['RMSE'], width, label='RMSE', alpha=0.8)
    plt.bar(x, valid_results['MAE'], width, label='MAE', alpha=0.8)
    plt.bar(x + width, valid_results['MAPE']/10, width, label='MAPE/10', alpha=0.8)
    plt.xlabel('Model', fontsize=12)
    plt.ylabel('Error Metric', fontsize=12)
    plt.title('Baseline Model Performance Comparison', fontsize=14, fontweight='bold')
    plt.xticks(x, valid_results['Model'], rotation=45, ha='right')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'baseline_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\nPhase 2 complete. Features and baselines ready.")
    return data_dict, baseline_results


def phase3_deep_learning(data_dict, baseline_results):
    """Phase 3: Deep Learning Model Training and Evaluation."""
    print_header("PHASE 3: DEEP LEARNING MODELS")
    
    X_train = data_dict['X_train']
    y_train = data_dict['y_train']
    X_val = data_dict['X_val']
    y_val = data_dict['y_val']
    X_test = data_dict['X_test']
    y_test = data_dict['y_test']
    
    print(f"\nData shapes:")
    print(f"  Train: {X_train.shape} -> {y_train.shape}")
    print(f"  Val:   {X_val.shape} -> {y_val.shape}")
    print(f"  Test:  {X_test.shape} -> {y_test.shape}")
    
    input_shape = (X_train.shape[1], X_train.shape[2])
    
    # Step 1: Train LSTM
    print("\n[STEP 1] Training LSTM model...")
    print("-" * 60)
    lstm_model = LSTMModel(input_shape=input_shape, config=LSTM_PARAMS)
    lstm_model.build()
    print("\nLSTM Architecture:")
    lstm_model.get_summary()
    
    lstm_model_path = os.path.join(MODELS_DIR, 'lstm_best.keras')
    lstm_history = lstm_model.train(X_train, y_train, X_val, y_val, model_path=lstm_model_path)
    print(f"\nLSTM model saved to: {lstm_model_path}")
    
    # Step 2: Train GRU
    print("\n[STEP 2] Training GRU model...")
    print("-" * 60)
    gru_model = GRUModel(input_shape=input_shape, config=GRU_PARAMS)
    gru_model.build()
    print("\nGRU Architecture:")
    gru_model.get_summary()
    
    gru_model_path = os.path.join(MODELS_DIR, 'gru_best.keras')
    gru_history = gru_model.train(X_train, y_train, X_val, y_val, model_path=gru_model_path)
    print(f"\nGRU model saved to: {gru_model_path}")
    
    # Step 3: Train CNN-LSTM
    print("\n[STEP 3] Training CNN-LSTM model...")
    print("-" * 60)
    cnn_lstm_model = CNNLSTMModel(input_shape=input_shape, config=CNN_LSTM_PARAMS)
    cnn_lstm_model.build()
    print("\nCNN-LSTM Architecture:")
    cnn_lstm_model.get_summary()
    
    cnn_lstm_model_path = os.path.join(MODELS_DIR, 'cnn_lstm_best.keras')
    cnn_lstm_history = cnn_lstm_model.train(X_train, y_train, X_val, y_val, model_path=cnn_lstm_model_path)
    print(f"\nCNN-LSTM model saved to: {cnn_lstm_model_path}")
    
    # Step 4: Evaluate all models
    print("\n[STEP 4] Evaluating all models on test set...")
    print("-" * 60)
    
    evaluator = ModelEvaluator(output_dir=RESULTS_DIR)
    
    print("\nEvaluating LSTM...")
    lstm_metrics = lstm_model.evaluate(X_test, y_test)
    lstm_pred = lstm_model.predict(X_test)
    print(f"  RMSE: {lstm_metrics['RMSE']:.4f}")
    print(f"  MAE:  {lstm_metrics['MAE']:.4f}")
    print(f"  MAPE: {lstm_metrics['MAPE']:.2f}%")
    evaluator.evaluate_model('LSTM', y_test, lstm_pred)
    
    print("\nEvaluating GRU...")
    gru_metrics = gru_model.evaluate(X_test, y_test)
    gru_pred = gru_model.predict(X_test)
    print(f"  RMSE: {gru_metrics['RMSE']:.4f}")
    print(f"  MAE:  {gru_metrics['MAE']:.4f}")
    print(f"  MAPE: {gru_metrics['MAPE']:.2f}%")
    evaluator.evaluate_model('GRU', y_test, gru_pred)
    
    print("\nEvaluating CNN-LSTM...")
    cnn_lstm_metrics = cnn_lstm_model.evaluate(X_test, y_test)
    cnn_lstm_pred = cnn_lstm_model.predict(X_test)
    print(f"  RMSE: {cnn_lstm_metrics['RMSE']:.4f}")
    print(f"  MAE:  {cnn_lstm_metrics['MAE']:.4f}")
    print(f"  MAPE: {cnn_lstm_metrics['MAPE']:.2f}%")
    evaluator.evaluate_model('CNN-LSTM', y_test, cnn_lstm_pred)
    
    # Step 5: Add baseline results for comparison
    print("\n[STEP 5] Combining with baseline results...")
    for _, row in baseline_results.iterrows():
        evaluator.results.append({
            'Model': row['Model'],
            'RMSE': row['RMSE'],
            'MAE': row['MAE'],
            'MAPE': row['MAPE'],
            'R²': np.nan
        })
    
    # Step 6: Generate comprehensive evaluation
    print("\n[STEP 6] Generating evaluation reports and visualizations...")
    
    evaluator.save_results('all_models_comparison.csv')
    evaluator.plot_comparison('model_comparison_complete.png')
    
    predictions_dict = {
        'LSTM': lstm_pred,
        'GRU': gru_pred,
        'CNN-LSTM': cnn_lstm_pred
    }
    evaluator.plot_predictions(y_test, predictions_dict, n_samples=500)
    evaluator.plot_error_distribution(y_test, predictions_dict)
    
    histories = {
        'LSTM': lstm_history,
        'GRU': gru_history,
        'CNN-LSTM': cnn_lstm_history
    }
    evaluator.plot_training_history(histories)
    evaluator.generate_summary_report('evaluation_summary.txt')
    
    # Step 7: Comprehensive Error Analysis
    print("\n[STEP 7] Performing comprehensive error analysis...")
    print("-" * 60)
    
    error_analyzer = ErrorAnalyzer(save_dir=FIGURES_DIR)
    
    # Get test timestamps for temporal analysis
    # Load processed data to get timestamps
    processed_file = os.path.join(PROCESSED_DATA_DIR, 'engineered_features.csv')
    df_full = pd.read_csv(processed_file, index_col=0, parse_dates=True)
    
    # Get test period timestamps (last 15% of data)
    test_size = len(y_test)
    test_timestamps = df_full.index[-test_size:]
    
    # Perform error analysis for each model
    error_results = {}
    for model_name, predictions in predictions_dict.items():
        print(f"\nAnalyzing {model_name}...")
        error_results[model_name] = error_analyzer.comprehensive_analysis(
            y_test, predictions, test_timestamps, model_name
        )
    
    # Save deep learning results with R² scores
    dl_results = pd.DataFrame({
        'Model': ['LSTM', 'GRU', 'CNN-LSTM'],
        'RMSE': [lstm_metrics['RMSE'], gru_metrics['RMSE'], cnn_lstm_metrics['RMSE']],
        'MAE': [lstm_metrics['MAE'], gru_metrics['MAE'], cnn_lstm_metrics['MAE']],
        'MAPE': [lstm_metrics['MAPE'], gru_metrics['MAPE'], cnn_lstm_metrics['MAPE']],
        'R2': [
            error_results['LSTM']['metrics']['R2'],
            error_results['GRU']['metrics']['R2'],
            error_results['CNN-LSTM']['metrics']['R2']
        ]
    })
    
    dl_results_file = os.path.join(RESULTS_DIR, 'dl_model_results.csv')
    dl_results.to_csv(dl_results_file, index=False)
    print(f"\n[+] Deep learning results saved to: {dl_results_file}")
    
    print("\nPhase 3 complete. All models trained, evaluated, and analyzed.")
    return evaluator, error_results


def main():
    """Run the complete analysis pipeline."""
    print("\n" + "="*70)
    print("ENERGY DEMAND FORECASTING - COMPLETE PIPELINE".center(70))
    print("="*70)
    print("\nThis will run all three phases:")
    print("  Phase 1: Data Exploration & Quality Assessment")
    print("  Phase 2: Feature Engineering & Baseline Models")
    print("  Phase 3: Deep Learning Models & Evaluation")
    print("\n" + "="*70)
    
    # Run all phases
    df_features = phase1_data_exploration()
    data_dict, baseline_results = phase2_feature_engineering(df_features)
    evaluator, error_results = phase3_deep_learning(data_dict, baseline_results)
    
    # Final Summary
    print_header("ANALYSIS COMPLETE - FINAL SUMMARY")
    
    results_df = evaluator.get_results_dataframe()
    print("\nAll Models Performance Summary:")
    print("="*70)
    print(results_df.to_string(index=False))
    print("="*70)
    
    print("\nBest Model Overall:")
    best = results_df.iloc[0]
    print(f"  Model: {best['Model']}")
    print(f"  RMSE:  {best['RMSE']:.4f}")
    print(f"  MAE:   {best['MAE']:.4f}")
    print(f"  MAPE:  {best['MAPE']:.2f}%")
    
    baseline_best = results_df[results_df['Model'] == 'ARIMA(1,0,1)']
    if not baseline_best.empty:
        baseline_rmse = baseline_best['RMSE'].values[0]
        improvement = ((baseline_rmse - best['RMSE']) / baseline_rmse) * 100
        print(f"\nImprovement over best baseline (ARIMA): {improvement:.2f}%")
    
    print("\nOutput Files:")
    print(f"  Models:         {MODELS_DIR}")
    print(f"  Results:        {RESULTS_DIR}")
    print(f"  Visualizations: {FIGURES_DIR}")
    
    print("\n" + "="*70)
    print("All phases completed successfully!".center(70))
    print("\nNext Steps:".center(70))
    print("  Run 'python generate_dissertation.py' to create dissertation chapters".center(70))
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
