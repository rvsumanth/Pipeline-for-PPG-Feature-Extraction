# dataset_preparation.py
"""
Production-grade dataset preparation module for PPG Feature Extraction Pipeline.

This module loads extracted PPG features and prepares them for feature selection:
- Data cleaning and validation
- Missing value imputation
- Low variance feature removal
- Correlation-based feature reduction

Outputs a clean, uniform dataset suitable for:
- Feature selection (SelectKBest, LASSO, RFE)
- Dimensionality reduction (PCA, t-SNE)
- Correlation analysis
- ML model training

NOTE: This script does NOT perform:
- Feature scaling (should be done after feature selection)
- Class balancing (should be done during model training)

Integrates with the existing pipeline structure and logging system.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime

# Project imports
from config import OUTPUT_DIR, get_logger

logger = get_logger(__name__)


class DatasetPreparationError(Exception):
    """Raised when dataset preparation fails."""
    pass


class DatasetPreprocessor:
    """
    Comprehensive dataset preprocessing for PPG features.
    
    Prepares a clean, uniform dataset for feature selection by:
    - Removing unstable and redundant features
    - Handling missing values
    - Ensuring all samples have identical feature sets
    """
    
    # Configuration constants
    NEAR_ZERO_VARIANCE_THRESHOLD = 1e-6
    MIN_UNIQUE_VALUES = 2
    CORRELATION_THRESHOLD = 0.95
    MISSING_THRESHOLD = 0.30  # 30%
    
    def __init__(
        self,
        input_path: Path = OUTPUT_DIR / "ppg_features_final.csv",
        output_path: Path = OUTPUT_DIR / "ppg_features_cleaned_uniform.csv"
    ):
        """
        Initialize dataset preprocessor.
        
        Args:
            input_path: Path to input features CSV
            output_path: Path for cleaned uniform output
        """
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        
        # Data storage
        self.df_original: Optional[pd.DataFrame] = None
        self.df_cleaned: Optional[pd.DataFrame] = None
        
        # Metadata
        self.label_column: Optional[str] = None
        self.feature_columns: List[str] = []
        
        # Statistics tracking
        self.stats = {
            'original_shape': None,
            'cleaned_shape': None,
            'features_removed': {
                'null_columns': 0,
                'alpha2_features': 0,
                'low_variance': 0,
                'high_correlation': 0,
                'high_missing': 0,
                'non_feature': 0
            },
            'missing_imputed': 0,
            'label_present': False
        }
        
        logger.info("DatasetPreprocessor initialized")
        logger.info(f"Input path: {self.input_path}")
        logger.info(f"Output path: {self.output_path}")
    
    def load_data(self) -> pd.DataFrame:
        """
        Load the dataset from CSV.
        
        Returns:
            Loaded DataFrame
            
        Raises:
            DatasetPreparationError: If loading fails
        """
        logger.info("="*60)
        logger.info("STEP 1: LOADING DATA")
        logger.info("="*60)
        
        if not self.input_path.exists():
            error_msg = f"Input file not found: {self.input_path}"
            logger.error(error_msg)
            raise DatasetPreparationError(error_msg)
        
        try:
            self.df_original = pd.read_csv(self.input_path)
            logger.info(f"  Loaded dataset: {self.df_original.shape}")
            logger.info(f"  Columns: {len(self.df_original.columns)}")
            logger.info(f"  Rows: {len(self.df_original)}")
            
            self.stats['original_shape'] = self.df_original.shape
            
            # Identify label column (if present)
            self._identify_label_column()
            
            if self.label_column:
                logger.info(f"  Label column identified: '{self.label_column}'")
                logger.info(f"  Unique values: {self.df_original[self.label_column].unique()}")
                logger.info(f"  Label will be preserved but not processed as feature")
                self.stats['label_present'] = True
            else:
                logger.info(" No label column found (optional for feature selection)")
                self.stats['label_present'] = False
            
            return self.df_original.copy()
        
        except pd.errors.EmptyDataError:
            error_msg = "Input CSV file is empty"
            logger.error(error_msg)
            raise DatasetPreparationError(error_msg)
        
        except Exception as e:
            error_msg = f"Failed to load data: {e}"
            logger.error(error_msg)
            raise DatasetPreparationError(error_msg)
    
    def _identify_label_column(self) -> None:
        """Identify the label column in the dataset (if present)."""
        possible_label_names = [
            'label', 'Label', 'target', 'Target', 
            'class', 'Class', 'diagnosis', 'Diagnosis'
        ]
        
        for col_name in possible_label_names:
            if col_name in self.df_original.columns:
                self.label_column = col_name
                return
        
        # Check for columns containing these terms
        for col in self.df_original.columns:
            if any(term in col.lower() for term in ['label', 'target', 'class', 'diagnosis']):
                self.label_column = col
                return
    
    def drop_non_feature_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove non-feature columns like patient_id.
        Preserve label column if present.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame without non-feature columns
        """
        logger.info("="*60)
        logger.info("STEP 2: REMOVING NON-FEATURE COLUMNS")
        logger.info("="*60)
        
        non_feature_cols = []
        
        # Remove patient_id and similar columns
        id_patterns = ['patient_id', 'id', 'patient', 'subject_id', 'participant_id']
        
        for col in df.columns:
            if col.lower() in id_patterns and col != self.label_column:
                non_feature_cols.append(col)
        
        if non_feature_cols:
            logger.info(f"Found {len(non_feature_cols)} non-feature columns")
            for col in non_feature_cols:
                logger.info(f"  Dropping: {col}")
            
            df = df.drop(columns=non_feature_cols)
            self.stats['features_removed']['non_feature'] = len(non_feature_cols)
            logger.info(f"  Dropped {len(non_feature_cols)} non-feature columns")
        else:
            logger.info("  No non-feature columns found")
        
        return df
    
    def drop_null_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop columns that are entirely null.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame without fully null columns
        """
        logger.info("="*60)
        logger.info("STEP 3: DROPPING FULLY NULL COLUMNS")
        logger.info("="*60)
        
        null_columns = df.columns[df.isnull().all()].tolist()
        
        if null_columns:
            logger.info(f"Found {len(null_columns)} fully null columns")
            for col in null_columns:
                logger.debug(f"  Dropping: {col}")
            
            df = df.drop(columns=null_columns)
            self.stats['features_removed']['null_columns'] = len(null_columns)
            logger.info(f"  Dropped {len(null_columns)} fully null columns")
        else:
            logger.info("  No fully null columns found")
        
        return df
    
    def drop_unstable_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop unstable alpha2 fractal features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame without alpha2 features
        """
        logger.info("="*60)
        logger.info("STEP 4: DROPPING ALPHA2 FRACTAL FEATURES")
        logger.info("="*60)
        
        alpha2_columns = [col for col in df.columns if 'alpha2' in col.lower()]
        
        if alpha2_columns:
            logger.info(f"Found {len(alpha2_columns)} alpha2 features")
            logger.info("Reason: These features are unstable and partially missing")
            for col in alpha2_columns:
                logger.debug(f"  Dropping: {col}")
            
            df = df.drop(columns=alpha2_columns)
            self.stats['features_removed']['alpha2_features'] = len(alpha2_columns)
            logger.info(f"  Dropped {len(alpha2_columns)} alpha2 features")
        else:
            logger.info("  No alpha2 features found")
        
        return df
    
    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Strategy:
        - Drop columns with >30% missing values
        - Impute remaining missing values with median
        - Ensure df.isnull().sum().sum() == 0 after this step
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with no missing values
        """
        logger.info("="*60)
        logger.info("STEP 5: HANDLING PARTIALLY MISSING COLUMNS")
        logger.info("="*60)
        
        # Get feature columns (exclude label if present)
        feature_cols = [col for col in df.columns if col != self.label_column]
        
        # Calculate missing percentages for features only
        missing_pct = df[feature_cols].isnull().sum() / len(df)
        columns_with_missing = missing_pct[missing_pct > 0].sort_values(ascending=False)
        
        if len(columns_with_missing) == 0:
            logger.info("  No missing values found in features")
        else:
            logger.info(f"Found missing values in {len(columns_with_missing)} feature columns")
            
            # Drop columns with >30% missing
            high_missing_cols = missing_pct[missing_pct > self.MISSING_THRESHOLD].index.tolist()
            
            if high_missing_cols:
                logger.info(f"\n→ Dropping {len(high_missing_cols)} columns with >{self.MISSING_THRESHOLD*100}% missing:")
                for col in high_missing_cols:
                    pct = missing_pct[col] * 100
                    logger.info(f"    {col}: {pct:.1f}% missing")
                
                df = df.drop(columns=high_missing_cols)
                self.stats['features_removed']['high_missing'] = len(high_missing_cols)
            
            # Impute remaining missing values with median
            remaining_missing = df[feature_cols].isnull().sum()
            remaining_missing = remaining_missing[remaining_missing > 0]
            cols_to_impute = remaining_missing.index.tolist()
            
            if cols_to_impute:
                logger.info(f"\n→ Imputing missing values in {len(cols_to_impute)} columns using median:")
                
                for col in cols_to_impute:
                    n_missing = df[col].isnull().sum()
                    median_value = df[col].median()
                    df[col] = df[col].fillna(median_value)
                    
                    logger.debug(f"    {col}: {n_missing} values → median={median_value:.4f}")
                    self.stats['missing_imputed'] += n_missing
                
                logger.info(f"  Imputed {self.stats['missing_imputed']} missing values")
        
        # Handle missing labels (if label column exists)
        if self.label_column and df[self.label_column].isnull().any():
            n_missing_labels = df[self.label_column].isnull().sum()
            logger.info(f"\n→ Dropping {n_missing_labels} rows with missing labels")
            df = df.dropna(subset=[self.label_column])
        
        # Final validation
        total_missing = df.isnull().sum().sum()
        if total_missing > 0:
            logger.warning(f" {total_missing} missing values still remain")
            # Drop any remaining rows with missing values
            df = df.dropna()
            logger.info(f"  Dropped rows with remaining missing values")
        
        logger.info(f"  Dataset is now complete: {df.isnull().sum().sum()} missing values")
        logger.info(f"  All {len(df)} patients now have equal feature count")
        
        return df
    
    def remove_low_variance(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove features with near-zero variance or too few unique values.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame without low variance features
        """
        logger.info("="*60)
        logger.info("STEP 6: REMOVING NEAR-ZERO VARIANCE FEATURES")
        logger.info("="*60)
        
        # Get feature columns (exclude label)
        feature_cols = [col for col in df.columns if col != self.label_column]
        
        low_variance_cols = []
        
        for col in feature_cols:
            if df[col].dtype in ['int64', 'float64']:
                variance = df[col].var()
                n_unique = df[col].nunique()
                
                if variance < self.NEAR_ZERO_VARIANCE_THRESHOLD or n_unique <= self.MIN_UNIQUE_VALUES:
                    low_variance_cols.append(col)
                    logger.debug(f"    Dropping {col}: var={variance:.2e}, unique={n_unique}")
        
        if low_variance_cols:
            logger.info(f"Found {len(low_variance_cols)} low variance features")
            logger.info(f"Criteria: variance < {self.NEAR_ZERO_VARIANCE_THRESHOLD} OR unique values <= {self.MIN_UNIQUE_VALUES}")
            
            df = df.drop(columns=low_variance_cols)
            self.stats['features_removed']['low_variance'] = len(low_variance_cols)
            logger.info(f" Dropped {len(low_variance_cols)} low variance features")
        else:
            logger.info(" No low variance features found")
        
        return df
    
    def remove_correlated_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove highly correlated features (correlation > 0.95).
        Uses upper triangle method.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame without highly correlated features
        """
        logger.info("="*60)
        logger.info("STEP 7: REMOVING HIGHLY CORRELATED FEATURES")
        logger.info("="*60)
        
        # Get numeric feature columns
        feature_cols = [col for col in df.columns 
                       if col != self.label_column and df[col].dtype in ['int64', 'float64']]
        
        if len(feature_cols) < 2:
            logger.info(" Not enough features for correlation analysis")
            return df
        
        # Compute correlation matrix
        logger.info(f"Computing correlation matrix for {len(feature_cols)} features...")
        logger.info(f"Threshold: {self.CORRELATION_THRESHOLD}")
        
        corr_matrix = df[feature_cols].corr().abs()
        
        # Find highly correlated pairs using upper triangle
        upper_triangle = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        upper_corr = corr_matrix.where(upper_triangle)
        
        # Find features to drop
        to_drop = [column for column in upper_corr.columns 
                  if any(upper_corr[column] > self.CORRELATION_THRESHOLD)]
        
        if to_drop:
            logger.info(f"Found {len(to_drop)} highly correlated features (threshold: {self.CORRELATION_THRESHOLD})")
            
            # Log some examples
            examples_shown = 0
            for col in to_drop:
                if examples_shown >= 5:
                    break
                correlated_with = upper_corr[col][upper_corr[col] > self.CORRELATION_THRESHOLD]
                if len(correlated_with) > 0:
                    partner = correlated_with.idxmax()
                    corr_value = correlated_with.max()
                    logger.info(f"  {col} <-> {partner}: {corr_value:.3f}")
                    examples_shown += 1
            
            if len(to_drop) > 5:
                logger.info(f"  ... and {len(to_drop) - 5} more")
            
            df = df.drop(columns=to_drop)
            self.stats['features_removed']['high_correlation'] = len(to_drop)
            logger.info(f" Dropped {len(to_drop)} correlated features")
        else:
            logger.info(" No highly correlated features found")
        
        return df
    
    def save_cleaned_dataset(self) -> None:
        """Save cleaned dataset to CSV file."""
        logger.info("="*60)
        logger.info("SAVING CLEANED DATASET")
        logger.info("="*60)
        
        if self.df_cleaned is None:
            logger.error("No cleaned dataset to save")
            return
        
        try:
            self.df_cleaned.to_csv(self.output_path, index=False)
            logger.info(f"  Saved cleaned dataset: {self.output_path}")
            logger.info(f"  Shape: {self.df_cleaned.shape}")
            logger.info(f"  Features: {self.df_cleaned.shape[1] - (1 if self.label_column else 0)}")
            logger.info(f"  Samples: {self.df_cleaned.shape[0]}")
        except Exception as e:
            logger.error(f"Failed to save cleaned dataset: {e}")
            raise DatasetPreparationError(f"Failed to save output: {e}")
    
    def print_summary(self) -> None:
        """Print comprehensive summary of preprocessing."""
        logger.info("="*60)
        logger.info("PREPROCESSING SUMMARY")
        logger.info("="*60)
        
        print("\n" + "="*70)
        print("DATASET PREPROCESSING COMPLETE")
        print("="*70)
        
        print(f"\nDATASET SHAPES:")
        print(f"  Original:  {self.stats['original_shape']}")
        print(f"  Cleaned:   {self.stats['cleaned_shape']}")
        
        print(f"\nFEATURES REMOVED:")
        total_removed = sum(self.stats['features_removed'].values())
        print(f"  Total: {total_removed}")
        for reason, count in self.stats['features_removed'].items():
            if count > 0:
                print(f"    - {reason}: {count}")
        
        print(f"\n📈 FINAL FEATURE COUNT:")
        if self.stats['cleaned_shape']:
            n_features = self.stats['cleaned_shape'][1]
            if self.stats['label_present']:
                n_features -= 1  # Exclude label
            print(f"  {n_features} features")
        
        print(f"\n💧 MISSING VALUES:")
        print(f"  Imputed: {self.stats['missing_imputed']}")
        print(f"  Remaining: 0 (dataset is complete)")
        
 
        
        print(f"\n📁 OUTPUT FILE:")
        print(f"  {self.output_path}")
        
        
        print("\n" + "="*70)
        print("✅ Clean, uniform dataset ready for feature selection!")
        print("="*70 + "\n")
    
    def run(self) -> pd.DataFrame:
        """
        Execute the complete preprocessing pipeline.
        
        Returns:
            Cleaned DataFrame
            
        Raises:
            DatasetPreparationError: If any step fails
        """
        start_time = datetime.now()
        
        logger.info("="*60)
        logger.info("PPG DATASET PREPARATION PIPELINE")
        logger.info("OBJECTIVE: Clean, Uniform Feature Dataset")
        logger.info("="*60)
        logger.info(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        try:
            # Step 1: Load data
            df = self.load_data()
            
            # Step 2: Remove non-feature columns
            df = self.drop_non_feature_columns(df)
            
            # Step 3: Drop fully null columns
            df = self.drop_null_columns(df)
            
            # Step 4: Drop alpha2 features
            df = self.drop_unstable_features(df)
            
            # Step 5: Handle missing values
            df = self.handle_missing(df)
            
            # Step 6: Remove low variance features
            df = self.remove_low_variance(df)
            
            # Step 7: Remove correlated features
            df = self.remove_correlated_features(df)
            
            # Update feature columns list
            self.feature_columns = [col for col in df.columns if col != self.label_column]
            logger.info(f"\n Final feature set: {len(self.feature_columns)} features")
            
            # Store cleaned dataset
            self.df_cleaned = df
            self.stats['cleaned_shape'] = df.shape
            
            # Save output
            self.save_cleaned_dataset()
            
            # Print summary
            self.print_summary()
            
            # Log completion
            elapsed = (datetime.now() - start_time).total_seconds()
            logger.info(f"Pipeline completed in {elapsed:.2f} seconds")
            
            return self.df_cleaned
        
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(traceback.format_exc())
            raise


def main():
    """Main entry point for dataset preparation."""
    try:
        # Initialize preprocessor
        preprocessor = DatasetPreprocessor()
        
        # Run pipeline
        df_cleaned = preprocessor.run()
        
        print(f"\n✅ Success!")
        print(f"Cleaned dataset: {len(df_cleaned)} samples, {len(df_cleaned.columns)} columns")
        
        # Determine feature count
        n_features = len(df_cleaned.columns)
        if preprocessor.label_column:
            n_features -= 1
        print(f"Features: {n_features}")
        
        return 0
    
    except DatasetPreparationError as e:
        print(f"\n❌ Dataset Preparation Failed:")
        print(f"   {e}")
        return 1
    
    except KeyboardInterrupt:
        print("\n⚠️  Process interrupted by user")
        return 1
    
    except Exception as e:
        print(f"\n❌ Unexpected error:")
        print(f"   {e}")
        import traceback
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    import sys
    sys.exit(main())
