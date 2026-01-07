"""
Exploratory Data Analysis (EDA) visualization module
Create insightful visualizations for understanding data patterns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


class EDAVisualizer:
    """Generate exploratory data analysis visualizations"""
    
    def __init__(self, save_dir: Path):
        """
        Initialize visualizer
        
        Args:
            save_dir: Directory to save figures
        """
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
    def plot_time_series(self, df: pd.DataFrame, columns: List[str],
                        title: str, ylabel: str, filename: str = None):
        """
        Plot time series data
        
        Args:
            df: DataFrame with datetime index
            columns: List of columns to plot
            title: Plot title
            ylabel: Y-axis label
            filename: Name to save plot (optional)
        """
        fig, ax = plt.subplots(figsize=(14, 6))
        
        for col in columns:
            ax.plot(df.index, df[col], label=col, alpha=0.7)
        
        ax.set_xlabel('Date')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
            print(f"  Saved: {filename}")
        
        plt.show()
        
    def plot_daily_patterns(self, df: pd.DataFrame, value_col: str,
                           filename: str = None):
        """
        Plot average daily consumption patterns
        
        Args:
            df: DataFrame with datetime index and value column
            value_col: Name of value column to analyze
            filename: Name to save plot (optional)
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Hourly pattern
        hourly_avg = df.groupby(df.index.hour)[value_col].mean()
        axes[0, 0].plot(hourly_avg.index, hourly_avg.values, marker='o', linewidth=2)
        axes[0, 0].set_xlabel('Hour of Day')
        axes[0, 0].set_ylabel(f'Average {value_col}')
        axes[0, 0].set_title('Average Consumption by Hour', fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Day of week pattern
        daily_avg = df.groupby(df.index.dayofweek)[value_col].mean()
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        axes[0, 1].bar(range(7), daily_avg.values, color='steelblue', alpha=0.7)
        axes[0, 1].set_xticks(range(7))
        axes[0, 1].set_xticklabels(day_names)
        axes[0, 1].set_xlabel('Day of Week')
        axes[0, 1].set_ylabel(f'Average {value_col}')
        axes[0, 1].set_title('Average Consumption by Day of Week', fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Monthly pattern
        monthly_avg = df.groupby(df.index.month)[value_col].mean()
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        axes[1, 0].plot(monthly_avg.index, monthly_avg.values, marker='o', 
                       linewidth=2, color='darkgreen')
        axes[1, 0].set_xticks(range(1, 13))
        axes[1, 0].set_xticklabels(month_names, rotation=45)
        axes[1, 0].set_xlabel('Month')
        axes[1, 0].set_ylabel(f'Average {value_col}')
        axes[1, 0].set_title('Average Consumption by Month', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Heatmap: Hour vs Day of Week
        pivot_data = df.pivot_table(
            values=value_col,
            index=df.index.hour,
            columns=df.index.dayofweek,
            aggfunc='mean'
        )
        sns.heatmap(pivot_data, cmap='YlOrRd', ax=axes[1, 1], 
                   xticklabels=day_names, cbar_kws={'label': value_col})
        axes[1, 1].set_xlabel('Day of Week')
        axes[1, 1].set_ylabel('Hour of Day')
        axes[1, 1].set_title('Consumption Heatmap (Hour × Day)', fontweight='bold')
        
        plt.tight_layout()
        
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
            print(f"  Saved: {filename}")
        
        plt.show()
        
    def plot_distributions(self, df: pd.DataFrame, columns: List[str],
                          filename: str = None):
        """
        Plot distributions of variables
        
        Args:
            df: DataFrame with data
            columns: List of columns to plot
            filename: Name to save plot (optional)
        """
        n_cols = len(columns)
        n_rows = (n_cols + 1) // 2
        
        fig, axes = plt.subplots(n_rows, 2, figsize=(14, 4 * n_rows))
        axes = axes.flatten() if n_cols > 1 else [axes]
        
        for idx, col in enumerate(columns):
            data = df[col].dropna()
            
            # Histogram with KDE
            axes[idx].hist(data, bins=50, alpha=0.7, edgecolor='black', density=True)
            data.plot(kind='kde', ax=axes[idx], linewidth=2, color='red')
            
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Density')
            axes[idx].set_title(f'Distribution of {col}', fontweight='bold')
            axes[idx].grid(True, alpha=0.3)
            
            # Add statistics
            mean_val = data.mean()
            median_val = data.median()
            axes[idx].axvline(mean_val, color='green', linestyle='--', 
                            label=f'Mean: {mean_val:.2f}')
            axes[idx].axvline(median_val, color='orange', linestyle='--',
                            label=f'Median: {median_val:.2f}')
            axes[idx].legend()
        
        # Remove extra subplots
        for idx in range(len(columns), len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
            print(f"  Saved: {filename}")
        
        plt.show()
        
    def plot_correlation_matrix(self, df: pd.DataFrame, 
                               features: List[str] = None,
                               filename: str = None):
        """
        Plot correlation heatmap
        
        Args:
            df: DataFrame with features
            features: List of features to include (None = all numeric)
            filename: Name to save plot (optional)
        """
        if features is None:
            features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        corr_matrix = df[features].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1, ax=ax,
                   cbar_kws={'label': 'Correlation'})
        
        ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
            print(f"  Saved: {filename}")
        
        plt.show()
        
    def plot_missing_data(self, df: pd.DataFrame, filename: str = None):
        """
        Visualize missing data patterns
        
        Args:
            df: DataFrame to analyze
            filename: Name to save plot (optional)
        """
        # Calculate missing percentage per column
        missing_pct = (df.isna().sum() / len(df)) * 100
        missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=False)
        
        if len(missing_pct) == 0:
            print("No missing data to visualize!")
            return
        
        fig, ax = plt.subplots(figsize=(12, max(6, len(missing_pct) * 0.3)))
        
        missing_pct.plot(kind='barh', ax=ax, color='coral', alpha=0.7)
        
        ax.set_xlabel('Missing Data (%)')
        ax.set_ylabel('Features')
        ax.set_title('Missing Data by Feature', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add percentage labels
        for i, v in enumerate(missing_pct.values):
            ax.text(v + 0.5, i, f'{v:.1f}%', va='center')
        
        plt.tight_layout()
        
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
            print(f"  Saved: {filename}")
        
        plt.show()
        
    def plot_weather_energy_relationship(self, df: pd.DataFrame,
                                        weather_col: str,
                                        energy_col: str,
                                        filename: str = None):
        """
        Plot relationship between weather and energy consumption
        
        Args:
            df: DataFrame with weather and energy data
            weather_col: Name of weather column
            energy_col: Name of energy column
            filename: Name to save plot (optional)
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Scatter plot
        axes[0].scatter(df[weather_col], df[energy_col], alpha=0.3, s=10)
        axes[0].set_xlabel(weather_col)
        axes[0].set_ylabel(energy_col)
        axes[0].set_title(f'{energy_col} vs {weather_col}', fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(df[weather_col], df[energy_col], 1)
        p = np.poly1d(z)
        axes[0].plot(df[weather_col], p(df[weather_col]), "r--", linewidth=2,
                    label=f'Trend: y={z[0]:.3f}x+{z[1]:.3f}')
        axes[0].legend()
        
        # Binned average
        bins = pd.cut(df[weather_col], bins=20)
        binned_avg = df.groupby(bins)[energy_col].mean()
        bin_centers = [interval.mid for interval in binned_avg.index]
        
        axes[1].plot(bin_centers, binned_avg.values, marker='o', linewidth=2)
        axes[1].set_xlabel(weather_col)
        axes[1].set_ylabel(f'Average {energy_col}')
        axes[1].set_title(f'Average {energy_col} by {weather_col} (Binned)',
                         fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
            print(f"  Saved: {filename}")
        
        plt.show()
