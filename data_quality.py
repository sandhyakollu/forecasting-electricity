"""
Data quality assessment module
Performs comprehensive checks on data quality and identifies issues
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns


class DataQualityChecker:
    """Perform data quality checks and generate reports"""
    
    def __init__(self):
        """Initialize quality checker"""
        self.quality_issues = {
            'missing_data': {},
            'outliers': {},
            'anomalies': {},
            'duplicates': {}
        }
    
    def check_missing_data(self, df: pd.DataFrame, name: str = "Dataset") -> Dict:
        """
        Check for missing data patterns
        
        Args:
            df: DataFrame to check
            name: Name of the dataset
            
        Returns:
            Dictionary with missing data statistics
        """
        print(f"\nChecking missing data in {name}...")
        
        missing_stats = {
            'total_cells': df.size,
            'missing_cells': df.isna().sum().sum(),
            'missing_percentage': (df.isna().sum().sum() / df.size) * 100,
            'columns_with_missing': {},
            'rows_with_missing': df.isna().any(axis=1).sum()
        }
        
        # Check each column
        for col in df.columns:
            missing_count = df[col].isna().sum()
            if missing_count > 0:
                missing_stats['columns_with_missing'][col] = {
                    'count': missing_count,
                    'percentage': (missing_count / len(df)) * 100
                }
        
        print(f"  Total missing: {missing_stats['missing_cells']:,} "
              f"({missing_stats['missing_percentage']:.2f}%)")
        print(f"  Rows with missing: {missing_stats['rows_with_missing']:,}")
        print(f"  Columns with missing: {len(missing_stats['columns_with_missing'])}")
        
        self.quality_issues['missing_data'][name] = missing_stats
        return missing_stats
    
    def check_outliers(self, df: pd.DataFrame, name: str = "Dataset",
                      threshold: float = 3.0) -> Dict:
        """
        Detect outliers using IQR and Z-score methods
        
        Args:
            df: DataFrame to check
            name: Name of the dataset
            threshold: Z-score threshold for outliers
            
        Returns:
            Dictionary with outlier statistics
        """
        print(f"\nChecking outliers in {name}...")
        
        outlier_stats = {
            'zscore_outliers': {},
            'iqr_outliers': {}
        }
        
        # Only check numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            # Skip columns with too many missing values
            if df[col].isna().sum() / len(df) > 0.5:
                continue
            
            # Z-score method
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            z_outliers = (z_scores > threshold).sum()
            
            # IQR method
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            iqr_outliers = ((df[col] < (Q1 - 1.5 * IQR)) | 
                           (df[col] > (Q3 + 1.5 * IQR))).sum()
            
            if z_outliers > 0:
                outlier_stats['zscore_outliers'][col] = {
                    'count': int(z_outliers),
                    'percentage': (z_outliers / len(df)) * 100
                }
            
            if iqr_outliers > 0:
                outlier_stats['iqr_outliers'][col] = {
                    'count': int(iqr_outliers),
                    'percentage': (iqr_outliers / len(df)) * 100
                }
        
        print(f"  Z-score outliers (>{threshold}σ): "
              f"{len(outlier_stats['zscore_outliers'])} columns affected")
        print(f"  IQR outliers: {len(outlier_stats['iqr_outliers'])} columns affected")
        
        self.quality_issues['outliers'][name] = outlier_stats
        return outlier_stats
    
    def check_temporal_consistency(self, df: pd.DataFrame, 
                                   expected_freq: str = "30T") -> Dict:
        """
        Check for temporal gaps and irregular frequencies
        
        Args:
            df: DataFrame with datetime index
            expected_freq: Expected frequency (e.g., '30T' for 30 minutes)
            
        Returns:
            Dictionary with temporal consistency statistics
        """
        print(f"\nChecking temporal consistency...")
        
        # Check for gaps
        time_diffs = df.index.to_series().diff()
        expected_diff = pd.Timedelta(expected_freq)
        
        gaps = time_diffs[time_diffs != expected_diff].dropna()
        
        temporal_stats = {
            'total_timestamps': len(df),
            'expected_frequency': expected_freq,
            'detected_frequency': pd.infer_freq(df.index[:100]),
            'gaps_found': len(gaps),
            'duplicate_timestamps': df.index.duplicated().sum()
        }
        
        if len(gaps) > 0:
            temporal_stats['gap_details'] = {
                'max_gap': gaps.max(),
                'min_gap': gaps.min(),
                'mean_gap': gaps.mean()
            }
        
        print(f"  Expected frequency: {expected_freq}")
        print(f"  Detected frequency: {temporal_stats['detected_frequency']}")
        print(f"  Gaps found: {temporal_stats['gaps_found']}")
        print(f"  Duplicate timestamps: {temporal_stats['duplicate_timestamps']}")
        
        return temporal_stats
    
    def check_data_ranges(self, df: pd.DataFrame, name: str = "Dataset") -> Dict:
        """
        Check if data values are within reasonable ranges
        
        Args:
            df: DataFrame to check
            name: Name of the dataset
            
        Returns:
            Dictionary with range statistics
        """
        print(f"\nChecking data ranges in {name}...")
        
        range_stats = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            col_data = df[col].dropna()
            if len(col_data) == 0:
                continue
                
            range_stats[col] = {
                'min': float(col_data.min()),
                'max': float(col_data.max()),
                'mean': float(col_data.mean()),
                'median': float(col_data.median()),
                'std': float(col_data.std()),
                'negative_values': int((col_data < 0).sum()),
                'zero_values': int((col_data == 0).sum())
            }
            
            # Flag suspicious values for energy data
            if 'energy' in name.lower():
                if range_stats[col]['negative_values'] > 0:
                    print(f"  WARNING: {col} has {range_stats[col]['negative_values']} "
                          f"negative values!")
                if range_stats[col]['max'] > 10:  # Suspiciously high consumption
                    print(f"  WARNING: {col} has very high max value: "
                          f"{range_stats[col]['max']:.2f} kWh")
        
        return range_stats
    
    def generate_quality_report(self) -> str:
        """
        Generate comprehensive quality report
        
        Returns:
            Formatted quality report as string
        """
        report = "\n" + "="*70 + "\n"
        report += "DATA QUALITY ASSESSMENT REPORT\n"
        report += "="*70 + "\n\n"
        
        # Missing data summary
        if self.quality_issues['missing_data']:
            report += "MISSING DATA SUMMARY:\n"
            report += "-" * 70 + "\n"
            for dataset, stats in self.quality_issues['missing_data'].items():
                report += f"\n{dataset}:\n"
                report += f"  Overall missing: {stats['missing_percentage']:.2f}%\n"
                report += f"  Affected rows: {stats['rows_with_missing']:,}\n"
                report += f"  Affected columns: {len(stats['columns_with_missing'])}\n"
        
        # Outlier summary
        if self.quality_issues['outliers']:
            report += "\n\nOUTLIER SUMMARY:\n"
            report += "-" * 70 + "\n"
            for dataset, stats in self.quality_issues['outliers'].items():
                report += f"\n{dataset}:\n"
                report += f"  Z-score outliers: {len(stats['zscore_outliers'])} columns\n"
                report += f"  IQR outliers: {len(stats['iqr_outliers'])} columns\n"
        
        report += "\n" + "="*70 + "\n"
        
        return report
