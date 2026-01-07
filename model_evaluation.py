"""
Model evaluation and comparison utilities.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import os


class ModelEvaluator:
    """
    Evaluate and compare multiple forecasting models.
    """
    
    def __init__(self, output_dir: str):
        """
        Initialize evaluator.
        
        Args:
            output_dir: Directory to save evaluation results
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results = []
        
    def evaluate_model(self, model_name: str, y_true: np.ndarray, 
                       y_pred: np.ndarray) -> Dict:
        """
        Calculate evaluation metrics for a model.
        
        Args:
            model_name: Name of the model
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Flatten arrays if needed
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        # Calculate metrics
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mae = np.mean(np.abs(y_true - y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        r2 = 1 - (np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
        
        metrics = {
            'Model': model_name,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'R²': r2
        }
        
        self.results.append(metrics)
        return metrics
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Get all results as a DataFrame.
        
        Returns:
            DataFrame with all model results
        """
        df = pd.DataFrame(self.results)
        return df.sort_values('RMSE')
    
    def save_results(self, filename: str = 'model_comparison.csv'):
        """
        Save results to CSV.
        
        Args:
            filename: Output filename
        """
        df = self.get_results_dataframe()
        filepath = os.path.join(self.output_dir, filename)
        df.to_csv(filepath, index=False)
        print(f"\n[+] Results saved to: {filepath}")
        return filepath
    
    def plot_comparison(self, filename: str = 'model_comparison.png'):
        """
        Create comparison plot of all models.
        
        Args:
            filename: Output filename
        """
        df = self.get_results_dataframe()
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # RMSE comparison
        axes[0].barh(df['Model'], df['RMSE'], color='steelblue', alpha=0.8)
        axes[0].set_xlabel('RMSE', fontsize=12)
        axes[0].set_title('Root Mean Squared Error', fontsize=13, fontweight='bold')
        axes[0].grid(axis='x', alpha=0.3)
        
        # MAE comparison
        axes[1].barh(df['Model'], df['MAE'], color='coral', alpha=0.8)
        axes[1].set_xlabel('MAE', fontsize=12)
        axes[1].set_title('Mean Absolute Error', fontsize=13, fontweight='bold')
        axes[1].grid(axis='x', alpha=0.3)
        
        # MAPE comparison
        axes[2].barh(df['Model'], df['MAPE'], color='mediumseagreen', alpha=0.8)
        axes[2].set_xlabel('MAPE (%)', fontsize=12)
        axes[2].set_title('Mean Absolute Percentage Error', fontsize=13, fontweight='bold')
        axes[2].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[+] Comparison plot saved: {filepath}")
        return filepath
    
    def plot_predictions(self, y_true: np.ndarray, predictions: Dict[str, np.ndarray],
                         n_samples: int = 500, filename: str = 'predictions_comparison.png'):
        """
        Plot predictions vs actual values for multiple models.
        
        Args:
            y_true: True values
            predictions: Dictionary of {model_name: predictions}
            n_samples: Number of samples to plot
            filename: Output filename
        """
        y_true = y_true.flatten()[:n_samples]
        
        n_models = len(predictions)
        fig, axes = plt.subplots(n_models, 1, figsize=(14, 4 * n_models))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, y_pred) in enumerate(predictions.items()):
            y_pred = y_pred.flatten()[:n_samples]
            
            axes[idx].plot(y_true, label='Actual', color='black', linewidth=2, alpha=0.7)
            axes[idx].plot(y_pred, label='Predicted', color='red', linewidth=1.5, alpha=0.7)
            axes[idx].set_title(f'{model_name} - Predictions vs Actual', 
                               fontsize=13, fontweight='bold')
            axes[idx].set_xlabel('Time Steps', fontsize=11)
            axes[idx].set_ylabel('Energy Consumption (kWh)', fontsize=11)
            axes[idx].legend(loc='upper right')
            axes[idx].grid(alpha=0.3)
        
        plt.tight_layout()
        
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[+] Predictions plot saved: {filepath}")
        return filepath
    
    def plot_error_distribution(self, y_true: np.ndarray, predictions: Dict[str, np.ndarray],
                                filename: str = 'error_distribution.png'):
        """
        Plot error distribution for multiple models.
        
        Args:
            y_true: True values
            predictions: Dictionary of {model_name: predictions}
            filename: Output filename
        """
        y_true = y_true.flatten()
        
        n_models = len(predictions)
        fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, y_pred) in enumerate(predictions.items()):
            y_pred = y_pred.flatten()
            errors = y_true - y_pred
            
            axes[idx].hist(errors, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
            axes[idx].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
            axes[idx].set_title(f'{model_name}\nError Distribution', 
                               fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Prediction Error (kWh)', fontsize=11)
            axes[idx].set_ylabel('Frequency', fontsize=11)
            axes[idx].legend()
            axes[idx].grid(alpha=0.3, axis='y')
            
            # Add stats text
            mean_error = np.mean(errors)
            std_error = np.std(errors)
            axes[idx].text(0.02, 0.98, f'Mean: {mean_error:.3f}\nStd: {std_error:.3f}',
                          transform=axes[idx].transAxes, verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                          fontsize=10)
        
        plt.tight_layout()
        
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[+] Error distribution plot saved: {filepath}")
        return filepath
    
    def plot_training_history(self, histories: Dict[str, Dict], 
                              filename: str = 'training_history.png'):
        """
        Plot training history for multiple models.
        
        Args:
            histories: Dictionary of {model_name: history_dict}
            filename: Output filename
        """
        n_models = len(histories)
        fig, axes = plt.subplots(n_models, 2, figsize=(14, 4 * n_models))
        
        if n_models == 1:
            axes = axes.reshape(1, -1)
        
        for idx, (model_name, history) in enumerate(histories.items()):
            # Loss plot
            axes[idx, 0].plot(history['loss'], label='Train Loss', linewidth=2)
            axes[idx, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
            axes[idx, 0].set_title(f'{model_name} - Loss', fontsize=12, fontweight='bold')
            axes[idx, 0].set_xlabel('Epoch', fontsize=11)
            axes[idx, 0].set_ylabel('MSE Loss', fontsize=11)
            axes[idx, 0].legend()
            axes[idx, 0].grid(alpha=0.3)
            
            # MAE plot
            axes[idx, 1].plot(history['mae'], label='Train MAE', linewidth=2)
            axes[idx, 1].plot(history['val_mae'], label='Val MAE', linewidth=2)
            axes[idx, 1].set_title(f'{model_name} - MAE', fontsize=12, fontweight='bold')
            axes[idx, 1].set_xlabel('Epoch', fontsize=11)
            axes[idx, 1].set_ylabel('MAE', fontsize=11)
            axes[idx, 1].legend()
            axes[idx, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[+] Training history plot saved: {filepath}")
        return filepath
    
    def generate_summary_report(self, filename: str = 'evaluation_summary.txt'):
        """
        Generate a text summary report.
        
        Args:
            filename: Output filename
        """
        df = self.get_results_dataframe()
        
        report = []
        report.append("=" * 70)
        report.append("MODEL EVALUATION SUMMARY REPORT")
        report.append("=" * 70)
        report.append("")
        report.append(f"Total models evaluated: {len(df)}")
        report.append("")
        report.append("-" * 70)
        report.append("PERFORMANCE RANKINGS (by RMSE)")
        report.append("-" * 70)
        report.append("")
        
        for idx, row in df.iterrows():
            report.append(f"{idx + 1}. {row['Model']}")
            report.append(f"   RMSE: {row['RMSE']:.4f}")
            report.append(f"   MAE:  {row['MAE']:.4f}")
            report.append(f"   MAPE: {row['MAPE']:.2f}%")
            report.append(f"   R²:   {row['R²']:.4f}")
            report.append("")
        
        report.append("-" * 70)
        report.append("BEST MODEL")
        report.append("-" * 70)
        best = df.iloc[0]
        report.append(f"Model: {best['Model']}")
        report.append(f"RMSE:  {best['RMSE']:.4f}")
        report.append(f"MAE:   {best['MAE']:.4f}")
        report.append(f"MAPE:  {best['MAPE']:.2f}%")
        report.append(f"R²:    {best['R²']:.4f}")
        report.append("")
        
        report.append("-" * 70)
        report.append("IMPROVEMENT OVER WORST MODEL")
        report.append("-" * 70)
        worst = df.iloc[-1]
        improvement = ((worst['RMSE'] - best['RMSE']) / worst['RMSE']) * 100
        report.append(f"RMSE improvement: {improvement:.2f}%")
        report.append("")
        
        report_text = "\n".join(report)
        
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, 'w') as f:
            f.write(report_text)
        
        print(f"[+] Summary report saved: {filepath}")
        print("\n" + report_text)
        
        return filepath
