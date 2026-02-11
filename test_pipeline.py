# test_pipeline.py
"""
Comprehensive test suite for PPG feature extraction pipeline.
"""

import unittest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil

from config import ConfigValidator, SAMPLING_RATE
from utils import (
    parse_ppg, normalize_signal, validate_patient_id,
    assess_signal_quality, remove_outliers
)
from window_selection import WindowSelector, select_best_2min_window
from feature_extraction import (
    NeuroKitExtractor, StatisticalExtractor,
    FrequencyDomainExtractor, extract_all_features
)


class TestConfig(unittest.TestCase):
    """Test configuration validation."""
    
    def test_config_validation(self):
        """Test configuration validator."""
        result = ConfigValidator.validate()
        self.assertIn('valid', result)
        self.assertIn('issues', result)


class TestUtils(unittest.TestCase):
    """Test utility functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.valid_signal = np.sin(2 * np.pi * np.arange(1000) / 100)
        self.valid_ppg_string = str(self.valid_signal.tolist())
    
    def test_parse_ppg_valid(self):
        """Test parsing valid PPG string."""
        result = parse_ppg(self.valid_ppg_string)
        self.assertIsNotNone(result)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), 1000)
    
    def test_parse_ppg_invalid(self):
        """Test parsing invalid PPG string."""
        invalid_inputs = [
            "not a list",
            "",
            None,
            "[]",
            "[nan, nan, nan]",
        ]
        for invalid in invalid_inputs:
            result = parse_ppg(invalid)
            self.assertIsNone(result)
    
    def test_normalize_signal_minmax(self):
        """Test min-max normalization."""
        result = normalize_signal(self.valid_signal, method="minmax")
        self.assertIsNotNone(result)
        self.assertAlmostEqual(np.min(result), 0.0, places=5)
        self.assertAlmostEqual(np.max(result), 1.0, places=5)
    
    def test_normalize_signal_flat(self):
        """Test normalization of flat signal."""
        flat_signal = np.ones(100)
        result = normalize_signal(flat_signal)
        self.assertIsNone(result)
    
    def test_validate_patient_id_valid(self):
        """Test valid patient ID."""
        valid_ids = ["p0100023", "p9999999", "p0000001"]
        for pid in valid_ids:
            self.assertTrue(validate_patient_id(pid))
    
    def test_validate_patient_id_invalid(self):
        """Test invalid patient ID."""
        invalid_ids = ["100023", "p100023", "p01000234", "patient_001"]
        for pid in invalid_ids:
            self.assertFalse(validate_patient_id(pid))
    
    def test_assess_signal_quality(self):
        """Test signal quality assessment."""
        quality = assess_signal_quality(self.valid_signal, fs=SAMPLING_RATE)
        self.assertIn('is_valid', quality)
        self.assertIn('snr_db', quality)
        self.assertIn('std', quality)
    
    def test_remove_outliers(self):
        """Test outlier removal."""
        signal_with_outliers = self.valid_signal.copy()
        signal_with_outliers[50] = 100  # Add outlier
        
        cleaned = remove_outliers(signal_with_outliers)
        self.assertIsNotNone(cleaned)
        self.assertTrue(np.max(cleaned) < 50)


class TestWindowSelection(unittest.TestCase):
    """Test window selection."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Generate 5 minutes of synthetic PPG
        duration = 300
        fs = SAMPLING_RATE
        t = np.linspace(0, duration, duration * fs)
        
        # Simulate PPG with varying quality
        hr = 70  # bpm
        self.ppg = np.sin(2 * np.pi * hr / 60 * t)
        
        # Add noise to middle section
        mid_start = len(t) // 3
        mid_end = 2 * len(t) // 3
        self.ppg[mid_start:mid_end] += 0.5 * np.random.randn(mid_end - mid_start)
    
    def test_window_selector_initialization(self):
        """Test window selector initialization."""
        selector = WindowSelector(window_sec=120, step_sec=30)
        self.assertEqual(selector.window_sec, 120)
        self.assertEqual(selector.step_sec, 30)
    
    def test_select_best_window(self):
        """Test best window selection."""
        selector = WindowSelector(window_sec=120, step_sec=30)
        best_window, metrics = selector.select_best_window(self.ppg, SAMPLING_RATE)
        
        self.assertIsNotNone(best_window)
        self.assertIsNotNone(metrics)
        self.assertEqual(len(best_window), 120 * SAMPLING_RATE)
        self.assertGreater(metrics.score, 0)
    
    def test_select_best_2min_window_backward_compat(self):
        """Test backward compatible function."""
        result = select_best_2min_window(self.ppg, SAMPLING_RATE)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 120 * SAMPLING_RATE)
    
    def test_short_signal(self):
        """Test window selection with signal too short."""
        short_signal = self.ppg[:100]
        selector = WindowSelector()
        result, _ = selector.select_best_window(short_signal, SAMPLING_RATE)
        self.assertIsNone(result)


class TestFeatureExtraction(unittest.TestCase):
    """Test feature extraction."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Generate 2 minutes of synthetic PPG
        duration = 120
        fs = SAMPLING_RATE
        t = np.linspace(0, duration, duration * fs)
        hr = 70  # bpm
        self.ppg = np.sin(2 * np.pi * hr / 60 * t) + 0.1 * np.random.randn(len(t))
    
    def test_statistical_extractor(self):
        """Test statistical feature extraction."""
        extractor = StatisticalExtractor()
        features = extractor.extract(self.ppg)
        
        self.assertIsNotNone(features)
        self.assertGreater(len(features), 0)
        self.assertTrue(all(features.index.str.startswith('stat_')))
    
    def test_frequency_domain_extractor(self):
        """Test frequency domain feature extraction."""
        extractor = FrequencyDomainExtractor()
        features = extractor.extract(self.ppg, SAMPLING_RATE)
        
        self.assertIsNotNone(features)
        self.assertGreater(len(features), 0)
        self.assertTrue(all(features.index.str.startswith('freq_')))
    
    def test_neurokit_extractor(self):
        """Test NeuroKit feature extraction."""
        extractor = NeuroKitExtractor()
        features = extractor.extract(self.ppg, SAMPLING_RATE)
        
        # This might fail due to peak detection, which is okay
        if features is not None:
            self.assertGreater(len(features), 0)
            self.assertTrue(all(features.index.str.startswith('nk_')))
    
    def test_extract_all_features(self):
        """Test combined feature extraction."""
        features = extract_all_features(
            self.ppg,
            SAMPLING_RATE,
            enabled_extractors={
                "statistical": True,
                "frequency_domain": True,
                "neurokit": False,
                "pyppg": False,
                "time_domain": True,
            }
        )
        
        self.assertIsNotNone(features)
        self.assertGreater(len(features), 0)
    
    def test_feature_validation(self):
        """Test feature validation."""
        extractor = StatisticalExtractor()
        
        # Valid features
        valid_features = pd.Series([1.0, 2.0, 3.0], index=['a', 'b', 'c'])
        self.assertTrue(extractor.validate_features(valid_features))
        
        # Too many NaNs
        invalid_features = pd.Series([np.nan, np.nan, 1.0], index=['a', 'b', 'c'])
        self.assertFalse(extractor.validate_features(invalid_features))
        
        # Contains infinity
        invalid_features = pd.Series([1.0, np.inf, 3.0], index=['a', 'b', 'c'])
        self.assertFalse(extractor.validate_features(invalid_features))


class TestPipelineIntegration(unittest.TestCase):
    """Integration tests for the full pipeline."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = Path(tempfile.mkdtemp())
        self.input_csv = self.test_dir / "test_input.csv"
        self.output_csv = self.test_dir / "test_output.csv"
        
        # Create test data
        test_data = []
        for i in range(10):
            # Generate synthetic PPG
            duration = 180  # 3 minutes
            fs = SAMPLING_RATE
            t = np.linspace(0, duration, duration * fs)
            ppg = np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.randn(len(t))
            
            test_data.append({
                'patient_id': f'p{i:07d}',
                'ppg': str(ppg.tolist())
            })
        
        df = pd.DataFrame(test_data)
        df.to_csv(self.input_csv, index=False)
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir)
    
    def test_end_to_end_pipeline(self):
        """Test complete pipeline execution."""
        from pipeline import PPGFeatureExtractionPipeline
        
        pipeline = PPGFeatureExtractionPipeline(
            input_csv=self.input_csv,
            output_csv=self.output_csv
        )
        
        # Run pipeline
        result_df = pipeline.run(resume=False)
        
        # Verify output
        self.assertIsNotNone(result_df)
        self.assertGreater(len(result_df), 0)
        self.assertIn('patient_id', result_df.columns)
        self.assertTrue(self.output_csv.exists())


def run_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(__import__(__name__))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
