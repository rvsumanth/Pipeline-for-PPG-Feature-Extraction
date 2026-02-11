# test_dataset_preparation.py
"""
Test suite for dataset preparation module.
"""

import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil

from dataset_preparation import DatasetPreprocessor, DatasetPreparationError


class TestDatasetPreprocessor(unittest.TestCase):
    """Test dataset preprocessing functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_dir = Path(tempfile.mkdtemp())
        
        # Create synthetic test data
        np.random.seed(42)
        n_samples = 100
        
        # Create feature data
        data = {
            'patient_id': [f'p{i:07d}' for i in range(n_samples)],
            'feature_1': np.random.randn(n_samples),
            'feature_2': np.random.randn(n_samples),
            'feature_3': np.random.randn(n_samples),
            'feature_alpha2': np.random.randn(n_samples),  # Should be dropped
            'constant_feature': np.ones(n_samples),  # Low variance, should be dropped
            'correlated_1': np.random.randn(n_samples),
            'label': np.random.choice(['CAD', 'Non-CAD'], n_samples)
        }
        
        # Make correlated_2 highly correlated with correlated_1
        data['correlated_2'] = data['correlated_1'] * 0.98 + np.random.randn(n_samples) * 0.02
        
        # Add some null values
        data['feature_with_nulls'] = np.random.randn(n_samples)
        data['feature_with_nulls'][0:10] = np.nan  # 10% missing
        
        data['feature_mostly_null'] = np.random.randn(n_samples)
        data['feature_mostly_null'][0:40] = np.nan  # 40% missing, should be dropped
        
        self.test_df = pd.DataFrame(data)
        
        # Save to CSV
        self.input_csv = self.test_dir / "test_features.csv"
        self.test_df.to_csv(self.input_csv, index=False)
        
        # Initialize preprocessor
        self.preprocessor = DatasetPreprocessor(
            input_path=self.input_csv,
            output_cleaned_path=self.test_dir / "cleaned.csv",
            output_balanced_path=self.test_dir / "balanced.csv"
        )
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir)
    
    def test_load_data(self):
        """Test data loading."""
        df = self.preprocessor.load_data()
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 100)
        self.assertIsNotNone(self.preprocessor.label_column)
        self.assertEqual(self.preprocessor.label_column, 'label')
    
    def test_load_data_no_label(self):
        """Test that missing label column raises error."""
        # Create dataset without label
        df_no_label = self.test_df.drop(columns=['label'])
        no_label_csv = self.test_dir / "no_label.csv"
        df_no_label.to_csv(no_label_csv, index=False)
        
        preprocessor = DatasetPreprocessor(input_path=no_label_csv)
        
        with self.assertRaises(DatasetPreparationError):
            preprocessor.load_data()
    
    def test_drop_alpha2_features(self):
        """Test alpha2 feature removal."""
        df = self.preprocessor.load_data()
        df_cleaned = self.preprocessor._drop_alpha2_features(df)
        
        # Check that alpha2 feature was removed
        self.assertNotIn('feature_alpha2', df_cleaned.columns)
    
    def test_remove_low_variance(self):
        """Test low variance feature removal."""
        df = self.preprocessor.load_data()
        df_cleaned = self.preprocessor._remove_low_variance_features(df)
        
        # Constant feature should be removed
        self.assertNotIn('constant_feature', df_cleaned.columns)
    
    def test_remove_correlated(self):
        """Test correlated feature removal."""
        df = self.preprocessor.load_data()
        df_cleaned = self.preprocessor._remove_correlated_features(df)
        
        # One of the correlated features should be removed
        correlated_present = (
            'correlated_1' in df_cleaned.columns and
            'correlated_2' in df_cleaned.columns
        )
        self.assertFalse(correlated_present)
    
    def test_remove_non_feature_columns(self):
        """Test patient_id removal."""
        df = self.preprocessor.load_data()
        df_cleaned = self.preprocessor._remove_non_feature_columns(df)
        
        self.assertNotIn('patient_id', df_cleaned.columns)
        self.assertIn('label', df_cleaned.columns)
    
    def test_handle_missing(self):
        """Test missing value handling."""
        df = self.preprocessor.load_data()
        df_handled = self.preprocessor.handle_missing(df)
        
        # High missing column should be dropped
        self.assertNotIn('feature_mostly_null', df_handled.columns)
        
        # Low missing column should be imputed
        if 'feature_with_nulls' in df_handled.columns:
            self.assertEqual(df_handled['feature_with_nulls'].isnull().sum(), 0)
    
    def test_scale_features(self):
        """Test feature scaling."""
        df = self.preprocessor.load_data()
        df_cleaned = self.preprocessor.clean_features()
        df_handled = self.preprocessor.handle_missing(df_cleaned)
        df_scaled = self.preprocessor.scale_features(df_handled)
        
        # Check that features are scaled
        feature_cols = [col for col in df_scaled.columns if col != 'label']
        if feature_cols:
            means = df_scaled[feature_cols].mean()
            self.assertTrue(np.allclose(means, 0, atol=1e-7))
    
    def test_full_pipeline(self):
        """Test complete preprocessing pipeline."""
        df_cleaned, df_balanced = self.preprocessor.run()
        
        # Check outputs exist
        self.assertIsNotNone(df_cleaned)
        self.assertIsNotNone(df_balanced)
        
        # Check that problematic columns were removed
        self.assertNotIn('patient_id', df_cleaned.columns)
        self.assertNotIn('feature_alpha2', df_cleaned.columns)
        
        # Check that label column exists
        self.assertIn('label', df_cleaned.columns)
        
        # Check files were saved
        self.assertTrue(self.preprocessor.output_cleaned_path.exists())
        self.assertTrue(self.preprocessor.output_balanced_path.exists())


def run_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestDatasetPreprocessor)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
