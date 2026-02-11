# feature_extraction.py
"""
Comprehensive feature extraction module for PPG signals.
Includes multiple feature extraction methods with robust error handling.
"""

import neurokit2 as nk
import pandas as pd
import numpy as np
from pyPPG import PPG
from typing import Optional, Dict, Any
from scipy import signal
from scipy.stats import entropy

from config import get_logger, FEATURE_EXTRACTORS

logger = get_logger(__name__)


class FeatureExtractionError(Exception):
    """Raised when feature extraction fails."""
    pass


class FeatureExtractor:
    """Base class for feature extractors."""
    
    def __init__(self, prefix: str):
        self.prefix = prefix
    
    def add_prefix(self, features: pd.Series) -> pd.Series:
        """Add prefix to feature names."""
        features.index = [f"{self.prefix}_{c}" for c in features.index]
        return features
    
    def validate_features(self, features: pd.Series) -> bool:
        """Validate extracted features."""
        if features is None or features.empty:
            return False
        
        # Check for too many NaN/Inf values
        nan_count = features.isna().sum()
        inf_count = np.isinf(features).sum()
        
        if nan_count > len(features) * 0.5:  # More than 50% NaN
            logger.warning(f"{self.prefix}: Too many NaN values ({nan_count}/{len(features)})")
            return False
        
        if inf_count > 0:
            logger.warning(f"{self.prefix}: Contains infinite values ({inf_count})")
            return False
        
        return True


class NeuroKitExtractor(FeatureExtractor):
    """NeuroKit2-based feature extraction."""
    
    def __init__(self):
        super().__init__("nk")
    
    def extract(self, ppg: np.ndarray, fs: int) -> Optional[pd.Series]:
        """
        Extract NeuroKit features.
        
        Args:
            ppg: PPG signal
            fs: Sampling frequency
        
        Returns:
            Feature series or None if extraction fails
        """
        try:
            # Process PPG signal
            signals, info = nk.ppg_process(ppg, sampling_rate=fs)
            
            peaks = info.get("PPG_Peaks", [])
            if peaks is None or len(peaks) < 30:
                logger.debug("Insufficient peaks for NeuroKit features")
                return None
            
            # Extract HRV features
            hrv = nk.hrv_time(peaks, sampling_rate=fs, show=False)
            
            # Extract morphological features
            morph = nk.ppg_intervalrelated(signals, sampling_rate=fs)
            
            # Combine features
            feats = pd.concat([hrv, morph], axis=1)
            
            if feats.empty:
                logger.debug("NeuroKit returned empty features")
                return None
            
            # Convert to series
            s = feats.iloc[0]
            
            # Add custom features
            s["num_peaks"] = len(peaks)
            s["mean_peak_amplitude"] = np.mean(signals["PPG_Clean"].iloc[peaks])
            
            # Add prefix
            s = self.add_prefix(s)
            
            # Validate
            if not self.validate_features(s):
                return None
            
            return s
        
        except Exception as e:
            logger.debug(f"NeuroKit extraction failed: {e}")
            return None


class PyPPGExtractor(FeatureExtractor):
    """pyPPG-based feature extraction."""
    
    def __init__(self):
        super().__init__("ppg")
    
    def extract(self, ppg: np.ndarray, fs: int) -> Optional[pd.Series]:
        """
        Extract pyPPG features.
        
        Args:
            ppg: PPG signal
            fs: Sampling frequency
        
        Returns:
            Feature series or None if extraction fails
        """
        try:
            ppg_obj = PPG(ppg=ppg, fs=fs, filtering=True)
            ppg_obj.get_features()
            
            if not isinstance(ppg_obj.features, dict):
                logger.debug("pyPPG features is not a dictionary")
                return None
            
            if not ppg_obj.features:
                logger.debug("pyPPG returned empty features")
                return None
            
            s = pd.Series(ppg_obj.features)
            
            # Add prefix
            s = self.add_prefix(s)
            
            # Validate
            if not self.validate_features(s):
                return None
            
            return s
        
        except Exception as e:
            logger.debug(f"pyPPG extraction failed: {e}")
            return None


class StatisticalExtractor(FeatureExtractor):
    """Statistical feature extraction."""
    
    def __init__(self):
        super().__init__("stat")
    
    def extract(self, ppg: np.ndarray, fs: int = None) -> Optional[pd.Series]:
        """
        Extract statistical features.
        
        Args:
            ppg: PPG signal
            fs: Sampling frequency (not used, for API consistency)
        
        Returns:
            Feature series or None if extraction fails
        """
        try:
            s = pd.Series(ppg)
            
            # Basic statistics
            feats = pd.Series({
                "mean": s.mean(),
                "std": s.std(),
                "var": s.var(),
                "skew": s.skew(),
                "kurtosis": s.kurtosis(),
                "min": s.min(),
                "max": s.max(),
                "range": s.max() - s.min(),
                "median": s.median(),
                "q25": s.quantile(0.25),
                "q75": s.quantile(0.75),
                "iqr": s.quantile(0.75) - s.quantile(0.25),
            })
            
            # Add percentiles
            for p in [5, 10, 90, 95]:
                feats[f"p{p}"] = s.quantile(p / 100)
            
            # Add coefficient of variation
            if feats["mean"] != 0:
                feats["cv"] = feats["std"] / abs(feats["mean"])
            else:
                feats["cv"] = 0.0
            
            # Add prefix
            feats = self.add_prefix(feats)
            
            # Validate
            if not self.validate_features(feats):
                return None
            
            return feats
        
        except Exception as e:
            logger.debug(f"Statistical extraction failed: {e}")
            return None


class FrequencyDomainExtractor(FeatureExtractor):
    """Frequency domain feature extraction."""
    
    def __init__(self):
        super().__init__("freq")
    
    def extract(self, ppg: np.ndarray, fs: int) -> Optional[pd.Series]:
        """
        Extract frequency domain features.
        
        Args:
            ppg: PPG signal
            fs: Sampling frequency
        
        Returns:
            Feature series or None if extraction fails
        """
        try:
            # Compute power spectral density
            freqs, psd = signal.welch(ppg, fs=fs, nperseg=min(256, len(ppg)))
            
            # Define frequency bands (typical for PPG/HR)
            vlf_band = (0.003, 0.04)  # Very low frequency
            lf_band = (0.04, 0.15)     # Low frequency
            hf_band = (0.15, 0.4)      # High frequency
            
            # Calculate power in each band
            vlf_power = np.trapz(psd[(freqs >= vlf_band[0]) & (freqs < vlf_band[1])])
            lf_power = np.trapz(psd[(freqs >= lf_band[0]) & (freqs < lf_band[1])])
            hf_power = np.trapz(psd[(freqs >= hf_band[0]) & (freqs < hf_band[1])])
            total_power = np.trapz(psd)
            
            feats = pd.Series({
                "vlf_power": vlf_power,
                "lf_power": lf_power,
                "hf_power": hf_power,
                "total_power": total_power,
                "lf_hf_ratio": lf_power / (hf_power + 1e-10),
                "vlf_pct": vlf_power / (total_power + 1e-10),
                "lf_pct": lf_power / (total_power + 1e-10),
                "hf_pct": hf_power / (total_power + 1e-10),
                "peak_freq": freqs[np.argmax(psd)],
                "spectral_entropy": entropy(psd + 1e-10),
            })
            
            # Add prefix
            feats = self.add_prefix(feats)
            
            # Validate
            if not self.validate_features(feats):
                return None
            
            return feats
        
        except Exception as e:
            logger.debug(f"Frequency domain extraction failed: {e}")
            return None


class TimeDomainExtractor(FeatureExtractor):
    """Advanced time domain feature extraction."""
    
    def __init__(self):
        super().__init__("time")
    
    def extract(self, ppg: np.ndarray, fs: int) -> Optional[pd.Series]:
        """
        Extract time domain features.
        
        Args:
            ppg: PPG signal
            fs: Sampling frequency
        
        Returns:
            Feature series or None if extraction fails
        """
        try:
            # First derivative (velocity)
            velocity = np.gradient(ppg)
            
            # Second derivative (acceleration)
            acceleration = np.gradient(velocity)
            
            # Zero crossings
            zero_crossings = np.sum(np.diff(np.sign(ppg - np.mean(ppg))) != 0)
            
            # Amplitude changes
            diff = np.diff(ppg)
            
            feats = pd.Series({
                "velocity_mean": np.mean(velocity),
                "velocity_std": np.std(velocity),
                "velocity_max": np.max(np.abs(velocity)),
                "acceleration_mean": np.mean(acceleration),
                "acceleration_std": np.std(acceleration),
                "zero_crossings": zero_crossings,
                "zero_crossing_rate": zero_crossings / len(ppg),
                "mean_absolute_change": np.mean(np.abs(diff)),
                "sum_absolute_change": np.sum(np.abs(diff)),
                "autocorr_lag1": np.corrcoef(ppg[:-1], ppg[1:])[0, 1] if len(ppg) > 1 else 0,
            })
            
            # Add prefix
            feats = self.add_prefix(feats)
            
            # Validate
            if not self.validate_features(feats):
                return None
            
            return feats
        
        except Exception as e:
            logger.debug(f"Time domain extraction failed: {e}")
            return None


# Main extraction functions (backward compatible)
def extract_neurokit_features(ppg: np.ndarray, fs: int) -> Optional[pd.Series]:
    """Extract NeuroKit features (backward compatible)."""
    extractor = NeuroKitExtractor()
    return extractor.extract(ppg, fs)


def extract_pyppg_features(ppg: np.ndarray, fs: int) -> Optional[pd.Series]:
    """Extract pyPPG features (backward compatible)."""
    extractor = PyPPGExtractor()
    return extractor.extract(ppg, fs)


def extract_statistical_features(ppg: np.ndarray) -> Optional[pd.Series]:
    """Extract statistical features (backward compatible)."""
    extractor = StatisticalExtractor()
    return extractor.extract(ppg)


def extract_all_features(
    ppg: np.ndarray,
    fs: int,
    enabled_extractors: Optional[Dict[str, bool]] = None
) -> Optional[pd.Series]:
    """
    Extract all features using enabled extractors.
    
    Args:
        ppg: PPG signal
        fs: Sampling frequency
        enabled_extractors: Dictionary of extractor names to boolean (enabled/disabled)
    
    Returns:
        Combined feature series or None if all extractions fail
    """
    if enabled_extractors is None:
        enabled_extractors = FEATURE_EXTRACTORS
    
    extractors = {
        "neurokit": NeuroKitExtractor(),
        "pyppg": PyPPGExtractor(),
        "statistical": StatisticalExtractor(),
        "frequency_domain": FrequencyDomainExtractor(),
        "time_domain": TimeDomainExtractor(),
    }
    
    combined_feats = []
    
    for name, extractor in extractors.items():
        if not enabled_extractors.get(name, False):
            continue
        
        try:
            feats = extractor.extract(ppg, fs)
            if feats is not None:
                combined_feats.append(feats)
                logger.debug(f"Extracted {len(feats)} features using {name}")
        except Exception as e:
            logger.warning(f"Feature extraction failed for {name}: {e}")
    
    if not combined_feats:
        logger.warning("All feature extractions failed")
        return None
    
    # Concatenate all features
    combined = pd.concat(combined_feats)
    
    # Remove duplicates (keep first)
    combined = combined[~combined.index.duplicated(keep="first")]
    
    logger.info(f"Successfully extracted {len(combined)} total features")
    
    return combined


if __name__ == "__main__":
    # Test feature extraction
    print("Testing feature extraction...")
    
    # Generate synthetic PPG
    duration = 120  # 2 minutes
    fs = 65
    t = np.linspace(0, duration, duration * fs)
    ppg = np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.randn(len(t))
    
    # Test each extractor
    extractors = {
        "NeuroKit": NeuroKitExtractor(),
        "PyPPG": PyPPGExtractor(),
        "Statistical": StatisticalExtractor(),
        "Frequency": FrequencyDomainExtractor(),
        "Time": TimeDomainExtractor(),
    }
    
    for name, extractor in extractors.items():
        feats = extractor.extract(ppg, fs)
        if feats is not None:
            print(f"✅ {name}: {len(feats)} features")
        else:
            print(f"❌ {name}: extraction failed")
    
    # Test combined extraction
    all_feats = extract_all_features(ppg, fs)
    if all_feats is not None:
        print(f"\n✅ Total combined features: {len(all_feats)}")
    else:
        print("\n❌ Combined extraction failed")
