# demo.py
"""
Demo script for analyzing PPG feature extraction results.
Provides visualization and statistical analysis of extracted features.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional

from config import FINAL_OUTPUT_CSV, OUTPUT_CSV, get_logger

logger = get_logger(__name__)


class FeatureAnalyzer:
    """Analyze extracted PPG features."""
    
    def __init__(self, csv_path: Path):
        """
        Initialize analyzer.
        
        Args:
            csv_path: Path to features CSV file
        """
        self.csv_path = csv_path
        self.df: Optional[pd.DataFrame] = None
        
    def load_data(self) -> bool:
        """
        Load feature data.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.df = pd.read_csv(self.csv_path)
            logger.info(f"Loaded {len(self.df)} samples with {self.df.shape[1]} columns")
            return True
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            return False
    
    def print_summary(self):
        """Print data summary."""
        if self.df is None:
            logger.error("No data loaded")
            return
        
        print("\n" + "="*60)
        print("FEATURE EXTRACTION RESULTS SUMMARY")
        print("="*60)
        
        print(f"\nDataset Shape: {self.df.shape}")
        print(f"  - Samples: {len(self.df)}")
        print(f"  - Features: {self.df.shape[1] - 1}")  # Exclude patient_id
        
        print("\nColumn Names:")
        for i, col in enumerate(self.df.columns, 1):
            print(f"  {i:3d}. {col}")
        
        print("\nData Types:")
        print(self.df.dtypes.value_counts())
        
        print("\nMissing Values:")
        missing = self.df.isnull().sum()
        if missing.sum() == 0:
            print("  No missing values ✓")
        else:
            print(missing[missing > 0])
        
        # Feature prefix analysis
        print("\nFeature Categories:")
        feature_cols = [c for c in self.df.columns if c != 'patient_id']
        
        categories = {}
        for col in feature_cols:
            prefix = col.split('_')[0]
            categories[prefix] = categories.get(prefix, 0) + 1
        
        for prefix, count in sorted(categories.items()):
            print(f"  {prefix:15s}: {count:3d} features")
        
        print("\n" + "="*60)
    
    def print_statistics(self):
        """Print statistical summary."""
        if self.df is None:
            logger.error("No data loaded")
            return
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        print("\n" + "="*60)
        print("STATISTICAL SUMMARY")
        print("="*60)
        
        stats = self.df[numeric_cols].describe()
        print(stats)
        
        print("\n" + "="*60)
    
    def analyze_feature_distributions(self):
        """Analyze feature distributions."""
        if self.df is None:
            logger.error("No data loaded")
            return
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        print("\n" + "="*60)
        print("FEATURE DISTRIBUTION ANALYSIS")
        print("="*60)
        
        for col in numeric_cols[:10]:  # First 10 features
            data = self.df[col].dropna()
            
            print(f"\n{col}:")
            print(f"  Mean: {data.mean():.4f}")
            print(f"  Std:  {data.std():.4f}")
            print(f"  Min:  {data.min():.4f}")
            print(f"  Max:  {data.max():.4f}")
            print(f"  Skew: {data.skew():.4f}")
            print(f"  Kurt: {data.kurtosis():.4f}")
        
        print("\n" + "="*60)
    
    def check_data_quality(self):
        """Check data quality issues."""
        if self.df is None:
            logger.error("No data loaded")
            return
        
        print("\n" + "="*60)
        print("DATA QUALITY CHECKS")
        print("="*60)
        
        issues = []
        
        # Check for infinite values
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            inf_count = np.isinf(self.df[col]).sum()
            if inf_count > 0:
                issues.append(f"  {col}: {inf_count} infinite values")
        
        # Check for extreme outliers
        for col in numeric_cols:
            data = self.df[col].dropna()
            if len(data) > 0:
                q1, q3 = data.quantile([0.25, 0.75])
                iqr = q3 - q1
                lower = q1 - 3 * iqr
                upper = q3 + 3 * iqr
                outliers = ((data < lower) | (data > upper)).sum()
                
                if outliers > len(data) * 0.1:  # More than 10% outliers
                    issues.append(f"  {col}: {outliers} extreme outliers ({outliers/len(data)*100:.1f}%)")
        
        if not issues:
            print("\n✓ No data quality issues detected")
        else:
            print("\n⚠ Quality issues found:")
            for issue in issues:
                print(issue)
        
        print("\n" + "="*60)
    
    def visualize_features(self, save_path: Optional[Path] = None):
        """
        Create visualization of features.
        
        Args:
            save_path: Optional path to save figure
        """
        if self.df is None:
            logger.error("No data loaded")
            return
        
        try:
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns[:6]
            
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.ravel()
            
            for i, col in enumerate(numeric_cols):
                data = self.df[col].dropna()
                axes[i].hist(data, bins=30, edgecolor='black', alpha=0.7)
                axes[i].set_title(col)
                axes[i].set_xlabel('Value')
                axes[i].set_ylabel('Frequency')
                axes[i].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Visualization saved to {save_path}")
            else:
                plt.show()
            
            plt.close()
        
        except Exception as e:
            logger.error(f"Visualization failed: {e}")
    
    def export_summary_report(self, output_path: Path):
        """
        Export summary report.
        
        Args:
            output_path: Path for output report
        """
        if self.df is None:
            logger.error("No data loaded")
            return
        
        try:
            with open(output_path, 'w') as f:
                f.write("PPG FEATURE EXTRACTION - ANALYSIS REPORT\n")
                f.write("="*60 + "\n\n")
                
                f.write(f"Dataset: {self.csv_path}\n")
                f.write(f"Samples: {len(self.df)}\n")
                f.write(f"Features: {self.df.shape[1] - 1}\n\n")
                
                f.write("Statistical Summary:\n")
                f.write(str(self.df.describe()) + "\n\n")
                
                f.write("Missing Values:\n")
                f.write(str(self.df.isnull().sum()) + "\n\n")
            
            logger.info(f"Report saved to {output_path}")
        
        except Exception as e:
            logger.error(f"Failed to export report: {e}")


def main():
    """Main demo function."""
    print("PPG Feature Extraction - Results Analysis")
    print("="*60)
    
    # Initialize analyzer
    opt = int(input('Select feature Extraction results to see \n 1. Extracted features \n 2. Cleaned Extracted features: '))
    if opt==1:
        analyzer = FeatureAnalyzer(OUTPUT_CSV)
    elif opt == 2:
         analyzer = FeatureAnalyzer(FINAL_OUTPUT_CSV)
    else:
            print('Invalid Option')

    # Load data
    if not analyzer.load_data():
        print("❌ Failed to load data")
        return
    
    # Print summaries
    analyzer.print_summary()
    analyzer.print_statistics()
    analyzer.check_data_quality()
    
    # Optional: Create visualization
    try:
        print("\nGenerating visualizations...")
        if opt == 1:
            analyzer.visualize_features(save_path=Path("output/Extracted_feature_distributions.png"))
        elif opt ==2:
            analyzer.visualize_features(save_path=Path("output/Extracted_feature_Cleaned_distributions.png"))
        

    except Exception as e:
        print(f"⚠ Visualization skipped: {e}")
    
    # Export report
    try:
        print("\nExporting summary report...")
        if opt ==1:
            analyzer.export_summary_report(Path("output/Extraction_analysis_report.txt"))
        elif opt == 2:
            analyzer.export_summary_report(Path("output/Cleaned_Extraction_analysis_report.txt"))
    except Exception as e:
        print(f"⚠ Report export failed: {e}")
    
    print("\n✅ Analysis complete!")


if __name__ == '__main__':
    main()
