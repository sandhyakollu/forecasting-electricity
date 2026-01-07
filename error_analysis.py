"""
Error Analysis Module
Comprehensive error analysis for regression models including residual analysis,
error distributions, and prediction intervals.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Tuple
from scipy import stats


class ErrorAnalyzer:
    """Comprehensive error analysis for regression models"""
    
    def __init__(self, save_dir: Path):
        """
        Initialize error analyzer
        
        Args:
            save_dir: Directory to save analysis plots
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive error metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        errors = y_true - y_pred
        
        metrics = {
            'RMSE': np.sqrt(np.mean(errors**2)),
            'MAE': np.mean(np.abs(errors)),
            'MAPE': np.mean(np.abs(errors / y_true)) * 100,
            'R2': 1 - (np.sum(errors**2) / np.sum((y_true - np.mean(y_true))**2)),
            'Mean_Error': np.mean(errors),
            'Std_Error': np.std(errors),
            'Max_Error': np.max(np.abs(errors)),
            'Median_Error': np.median(np.abs(errors)),
            'Q25_Error': np.percentile(np.abs(errors), 25),
            'Q75_Error': np.percentile(np.abs(errors), 75)
        }
        
        return metrics
    
    def plot_residual_analysis(self, y_true: np.ndarray, y_pred: np.ndarray, 
                               model_name: str) -> str:
        """
        Create comprehensive residual analysis plots
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
            
        Returns:
            Path to saved figure
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Residuals vs Predicted Values
        axes[0, 0].scatter(y_pred, residuals, alpha=0.5, s=10)
        axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 0].set_xlabel('Predicted Values (kWh)', fontsize=11)
        axes[0, 0].set_ylabel('Residuals (kWh)', fontsize=11)
        axes[0, 0].set_title('Residual Plot', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Q-Q Plot
        stats.probplot(residuals, dist="norm", plot=axes[0, 1])
        axes[0, 1].set_title('Q-Q Plot (Normality Check)', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Residual Distribution
        axes[1, 0].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1, 0].set_xlabel('Residuals (kWh)', fontsize=11)
        axes[1, 0].set_ylabel('Frequency', fontsize=11)
        axes[1, 0].set_title('Residual Distribution', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Absolute Residuals vs Predicted (Heteroscedasticity check)
        axes[1, 1].scatter(y_pred, np.abs(residuals), alpha=0.5, s=10)
        axes[1, 1].set_xlabel('Predicted Values (kWh)', fontsize=11)
        axes[1, 1].set_ylabel('Absolute Residuals (kWh)', fontsize=11)
        axes[1, 1].set_title('Scale-Location Plot', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'{model_name} - Residual Analysis', 
                     fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        filepath = self.save_dir / f'{model_name}_residual_analysis.png'
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def plot_prediction_intervals(self, y_true: np.ndarray, y_pred: np.ndarray,
                                  timestamps: pd.DatetimeIndex, model_name: str,
                                  sample_size: int = 500) -> str:
        """
        Plot predictions with confidence intervals
        
        Args:
            y_true: True values
            y_pred: Predicted values
            timestamps: Time index
            model_name: Name of the model
            sample_size: Number of samples to plot
            
        Returns:
            Path to saved figure
        """
        # Sample data for better visualization
        indices = np.linspace(0, len(y_true)-1, sample_size, dtype=int)
        
        residuals = y_true - y_pred
        std_residual = np.std(residuals)
        
        # Calculate prediction intervals
        lower_bound = y_pred - 1.96 * std_residual
        upper_bound = y_pred + 1.96 * std_residual
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.plot(timestamps[indices], y_true[indices], 'o-', 
                label='Actual', alpha=0.7, markersize=3)
        ax.plot(timestamps[indices], y_pred[indices], 's-', 
                label='Predicted', alpha=0.7, markersize=3)
        ax.fill_between(timestamps[indices], 
                        lower_bound[indices], 
                        upper_bound[indices],
                        alpha=0.2, label='95% Prediction Interval')
        
        ax.set_xlabel('Time', fontsize=11)
        ax.set_ylabel('Energy Consumption (kWh)', fontsize=11)
        ax.set_title(f'{model_name} - Predictions with 95% Confidence Intervals',
                    fontsize=12, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filepath = self.save_dir / f'{model_name}_prediction_intervals.png'
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def plot_error_by_time(self, y_true: np.ndarray, y_pred: np.ndarray,
                          timestamps: pd.DatetimeIndex, model_name: str) -> str:
        """
        Plot error patterns over time
        
        Args:
            y_true: True values
            y_pred: Predicted values
            timestamps: Time index
            model_name: Name of the model
            
        Returns:
            Path to saved figure
        """
        errors = y_true - y_pred
        df = pd.DataFrame({
            'error': errors,
            'abs_error': np.abs(errors),
            'hour': timestamps.hour,
            'day_of_week': timestamps.dayofweek
        })
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Error by hour of day
        hourly_stats = df.groupby('hour')['abs_error'].agg(['mean', 'std'])
        axes[0].plot(hourly_stats.index, hourly_stats['mean'], 'o-', linewidth=2)
        axes[0].fill_between(hourly_stats.index,
                            hourly_stats['mean'] - hourly_stats['std'],
                            hourly_stats['mean'] + hourly_stats['std'],
                            alpha=0.3)
        axes[0].set_xlabel('Hour of Day', fontsize=11)
        axes[0].set_ylabel('Mean Absolute Error (kWh)', fontsize=11)
        axes[0].set_title('Error by Hour of Day', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xticks(range(0, 24, 3))
        
        # Error by day of week
        dow_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        dow_stats = df.groupby('day_of_week')['abs_error'].agg(['mean', 'std'])
        axes[1].bar(range(7), dow_stats['mean'], yerr=dow_stats['std'],
                   capsize=5, alpha=0.7)
        axes[1].set_xlabel('Day of Week', fontsize=11)
        axes[1].set_ylabel('Mean Absolute Error (kWh)', fontsize=11)
        axes[1].set_title('Error by Day of Week', fontsize=12, fontweight='bold')
        axes[1].set_xticks(range(7))
        axes[1].set_xticklabels(dow_labels)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.suptitle(f'{model_name} - Temporal Error Patterns',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        filepath = self.save_dir / f'{model_name}_temporal_errors.png'
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def generate_error_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                            model_name: str) -> pd.DataFrame:
        """
        Generate comprehensive error statistics report
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
            
        Returns:
            DataFrame with error statistics
        """
        metrics = self.calculate_metrics(y_true, y_pred)
        
        # Additional statistics
        errors = y_true - y_pred
        percent_errors = np.abs(errors / y_true) * 100
        
        report = pd.DataFrame({
            'Metric': [
                'Root Mean Squared Error (RMSE)',
                'Mean Absolute Error (MAE)',
                'Mean Absolute Percentage Error (MAPE)',
                'R-squared (R²)',
                'Mean Error (Bias)',
                'Standard Deviation of Errors',
                'Maximum Absolute Error',
                'Median Absolute Error',
                '25th Percentile Error',
                '75th Percentile Error',
                'Predictions within 5% of actual',
                'Predictions within 10% of actual',
                'Predictions within 20% of actual'
            ],
            'Value': [
                f"{metrics['RMSE']:.4f} kWh",
                f"{metrics['MAE']:.4f} kWh",
                f"{metrics['MAPE']:.2f}%",
                f"{metrics['R2']:.4f}",
                f"{metrics['Mean_Error']:.4f} kWh",
                f"{metrics['Std_Error']:.4f} kWh",
                f"{metrics['Max_Error']:.4f} kWh",
                f"{metrics['Median_Error']:.4f} kWh",
                f"{metrics['Q25_Error']:.4f} kWh",
                f"{metrics['Q75_Error']:.4f} kWh",
                f"{np.sum(percent_errors <= 5) / len(percent_errors) * 100:.1f}%",
                f"{np.sum(percent_errors <= 10) / len(percent_errors) * 100:.1f}%",
                f"{np.sum(percent_errors <= 20) / len(percent_errors) * 100:.1f}%"
            ]
        })
        
        return report
    
    def comprehensive_analysis(self, y_true: np.ndarray, y_pred: np.ndarray,
                              timestamps: pd.DatetimeIndex, model_name: str) -> Dict:
        """
        Perform comprehensive error analysis
        
        Args:
            y_true: True values
            y_pred: Predicted values
            timestamps: Time index
            model_name: Name of the model
            
        Returns:
            Dictionary with analysis results and file paths
        """
        print(f"\nPerforming comprehensive error analysis for {model_name}...")
        
        results = {}
        
        # Calculate metrics
        results['metrics'] = self.calculate_metrics(y_true, y_pred)
        
        # Generate plots
        results['residual_plot'] = self.plot_residual_analysis(
            y_true, y_pred, model_name)
        print(f"  [+] Residual analysis plot saved")
        
        results['prediction_intervals'] = self.plot_prediction_intervals(
            y_true, y_pred, timestamps, model_name)
        print(f"  [+] Prediction intervals plot saved")
        
        results['temporal_errors'] = self.plot_error_by_time(
            y_true, y_pred, timestamps, model_name)
        print(f"  [+] Temporal error analysis saved")
        
        # Generate report
        results['report'] = self.generate_error_report(y_true, y_pred, model_name)
        
        report_path = self.save_dir / f'{model_name}_error_report.csv'
        results['report'].to_csv(report_path, index=False)
        print(f"  [+] Error report saved to {report_path}")
        
        return results
