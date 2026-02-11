# utils.py
"""
Utility functions for PPG signal processing and data handling.
Includes parsing, validation, normalization, and quality assessment.
"""

import ast
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any
from scipy import signal
from scipy.stats import zscore
import re

from config import (
    SAMPLING_RATE,
    MIN_SIGNAL_LENGTH,
    MAX_SIGNAL_LENGTH,
    MIN_SIGNAL_STD,
    MAX_ALLOWED_NAN_RATIO,
    MIN_SNR_DB,
    PATIENT_ID_PATTERN,
    get_logger
)

logger = get_logger(__name__)


class SignalQualityError(Exception):
    """Raised when signal quality is insufficient."""
    pass


class DataValidationError(Exception):
    """Raised when data validation fails."""
    pass


def validate_patient_id(patient_id: str) -> bool:
    """
    Validate patient ID format.
    
    Args:
        patient_id: Patient identifier string
    
    Returns:
        True if valid, False otherwise
    """
    if not isinstance(patient_id, str):
        return False
    return bool(re.match(PATIENT_ID_PATTERN, patient_id))


def parse_ppg(ppg_string: str) -> Optional[np.ndarray]:
    """
    Convert string list to numpy array with comprehensive validation.
    
    Args:
        ppg_string: String representation of PPG array
    
    Returns:
        Numpy array or None if parsing fails
    
    Raises:
        DataValidationError: If input is invalid
    """
    if not isinstance(ppg_string, str):
        logger.warning(f"Invalid input type: {type(ppg_string)}")
        return None
    
    if not ppg_string.strip():
        logger.warning("Empty PPG string")
        return None
    
    try:
        # Parse string to list
        parsed_list = ast.literal_eval(ppg_string)
        
        if not isinstance(parsed_list, (list, tuple)):
            logger.warning(f"Parsed data is not a list/tuple: {type(parsed_list)}")
            return None
        
        # Convert to numpy array
        ppg_array = np.array(parsed_list, dtype=float)
        
        # Validate array
        if ppg_array.size == 0:
            logger.warning("Empty array after conversion")
            return None
        
        # Check for NaN/Inf values
        nan_ratio = np.isnan(ppg_array).sum() / len(ppg_array)
        if nan_ratio > MAX_ALLOWED_NAN_RATIO:
            logger.warning(f"Too many NaN values: {nan_ratio:.2%}")
            return None
        
        if np.isinf(ppg_array).any():
            logger.warning("Array contains infinite values")
            return None
        
        # Length validation
        if len(ppg_array) < MIN_SIGNAL_LENGTH:
            logger.debug(f"Signal too short: {len(ppg_array)} < {MIN_SIGNAL_LENGTH}")
            return None
        
        if len(ppg_array) > MAX_SIGNAL_LENGTH:
            logger.warning(f"Signal too long (truncating): {len(ppg_array)} > {MAX_SIGNAL_LENGTH}")
            ppg_array = ppg_array[:MAX_SIGNAL_LENGTH]
        
        return ppg_array
    
    except (ValueError, SyntaxError) as e:
        logger.warning(f"Failed to parse PPG string: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error parsing PPG: {e}")
        return None


def normalize_signal(ppg: np.ndarray, method: str = "minmax") -> Optional[np.ndarray]:
    """
    Normalize PPG signal with multiple methods.
    
    Args:
        ppg: Input PPG signal
        method: Normalization method ('minmax', 'zscore', 'robust')
    
    Returns:
        Normalized signal or None if normalization fails
    """
    if ppg is None or len(ppg) == 0:
        return None
    
    try:
        # Remove NaN values
        if np.isnan(ppg).any():
            ppg = ppg[~np.isnan(ppg)]
        
        if len(ppg) < MIN_SIGNAL_LENGTH:
            return None
        
        if method == "minmax":
            ppg_min = np.min(ppg)
            ppg_max = np.max(ppg)
            denom = ppg_max - ppg_min
            
            if denom == 0 or denom < MIN_SIGNAL_STD:
                logger.warning("Signal has zero or near-zero range")
                return None
            
            normalized = (ppg - ppg_min) / denom
        
        elif method == "zscore":
            if np.std(ppg) < MIN_SIGNAL_STD:
                logger.warning("Signal has insufficient variation for z-score normalization")
                return None
            normalized = zscore(ppg)
        
        elif method == "robust":
            # Robust scaling using median and IQR
            median = np.median(ppg)
            q75, q25 = np.percentile(ppg, [75, 25])
            iqr = q75 - q25
            
            if iqr < MIN_SIGNAL_STD:
                logger.warning("Signal has insufficient IQR for robust normalization")
                return None
            
            normalized = (ppg - median) / iqr
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        return normalized
    
    except Exception as e:
        logger.error(f"Normalization failed: {e}")
        return None


def calculate_snr(signal: np.ndarray, fs: int = SAMPLING_RATE) -> float:
    """
    Calculate Signal-to-Noise Ratio (SNR) in dB.
    
    Args:
        signal: Input signal
        fs: Sampling frequency
    
    Returns:
        SNR in decibels
    """
    try:
        # Use bandpass filter to separate signal and noise
        # Typical PPG frequency range: 0.5-8 Hz
        nyquist = fs / 2
        low = 0.5 / nyquist
        high = 8.0 / nyquist
        
        b, a = signal.butter(4, [low, high], btype='band')
        filtered_signal = signal.filtfilt(b, a, signal)
        
        # Signal power
        signal_power = np.mean(filtered_signal ** 2)
        
        # Noise estimation (residual)
        noise = signal - filtered_signal
        noise_power = np.mean(noise ** 2)
        
        if noise_power == 0:
            return np.inf
        
        snr_db = 10 * np.log10(signal_power / noise_power)
        return snr_db
    
    except Exception as e:
        logger.warning(f"SNR calculation failed: {e}")
        return 0.0


def assess_signal_quality(ppg: np.ndarray, fs: int = SAMPLING_RATE) -> Dict[str, Any]:
    """
    Comprehensive signal quality assessment.
    
    Args:
        ppg: PPG signal
        fs: Sampling frequency
    
    Returns:
        Dictionary with quality metrics and overall assessment
    """
    quality_metrics = {
        "length": len(ppg),
        "is_valid": True,
        "issues": []
    }
    
    try:
        # Check signal variation
        std_dev = np.std(ppg)
        quality_metrics["std"] = std_dev
        
        if std_dev < MIN_SIGNAL_STD:
            quality_metrics["is_valid"] = False
            quality_metrics["issues"].append("Insufficient signal variation")
        
        # Check for NaN/Inf
        nan_count = np.isnan(ppg).sum()
        inf_count = np.isinf(ppg).sum()
        quality_metrics["nan_count"] = nan_count
        quality_metrics["inf_count"] = inf_count
        
        if nan_count > 0 or inf_count > 0:
            quality_metrics["is_valid"] = False
            quality_metrics["issues"].append("Contains NaN or Inf values")
        
        # Calculate SNR
        snr = calculate_snr(ppg, fs)
        quality_metrics["snr_db"] = snr
        
        if snr < MIN_SNR_DB:
            quality_metrics["is_valid"] = False
            quality_metrics["issues"].append(f"Low SNR: {snr:.2f} dB")
        
        # Check for clipping
        clip_ratio = (np.sum(ppg == np.min(ppg)) + np.sum(ppg == np.max(ppg))) / len(ppg)
        quality_metrics["clip_ratio"] = clip_ratio
        
        if clip_ratio > 0.1:  # More than 10% clipping
            quality_metrics["is_valid"] = False
            quality_metrics["issues"].append(f"Signal clipping detected: {clip_ratio:.2%}")
        
        # Check stationarity (simple check using variance in chunks)
        chunk_size = len(ppg) // 5
        chunk_vars = [np.var(ppg[i:i+chunk_size]) for i in range(0, len(ppg) - chunk_size, chunk_size)]
        var_ratio = np.max(chunk_vars) / (np.mean(chunk_vars) + 1e-10)
        quality_metrics["variance_ratio"] = var_ratio
        
        if var_ratio > 10:  # High non-stationarity
            quality_metrics["issues"].append(f"High non-stationarity: {var_ratio:.2f}")
        
    except Exception as e:
        logger.error(f"Quality assessment failed: {e}")
        quality_metrics["is_valid"] = False
        quality_metrics["issues"].append(f"Assessment error: {str(e)}")
    
    return quality_metrics


def remove_outliers(ppg: np.ndarray, threshold: float = 3.5) -> np.ndarray:
    """
    Remove outliers using modified z-score method.
    
    Args:
        ppg: Input signal
        threshold: Z-score threshold for outlier detection
    
    Returns:
        Signal with outliers removed (interpolated)
    """
    try:
        median = np.median(ppg)
        mad = np.median(np.abs(ppg - median))
        
        if mad == 0:
            return ppg
        
        modified_z_scores = 0.6745 * (ppg - median) / mad
        outlier_mask = np.abs(modified_z_scores) > threshold
        
        # Interpolate outliers
        if outlier_mask.any():
            ppg_clean = ppg.copy()
            outlier_indices = np.where(outlier_mask)[0]
            valid_indices = np.where(~outlier_mask)[0]
            
            ppg_clean[outlier_indices] = np.interp(
                outlier_indices,
                valid_indices,
                ppg[valid_indices]
            )
            
            logger.debug(f"Removed {outlier_mask.sum()} outliers ({outlier_mask.sum()/len(ppg):.2%})")
            return ppg_clean
        
        return ppg
    
    except Exception as e:
        logger.warning(f"Outlier removal failed: {e}")
        return ppg


def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, list]:
    """
    Validate input DataFrame structure and content.
    
    Args:
        df: Input DataFrame
    
    Returns:
        Tuple of (is_valid, list_of_issues)
    """
    issues = []
    
    # Check required columns
    missing_cols = set(["patient_id", "ppg"]) - set(df.columns)
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")
    
    # Check for empty DataFrame
    if df.empty:
        issues.append("DataFrame is empty")
    
    # Check for duplicate patient IDs
    if "patient_id" in df.columns:
        duplicates = df["patient_id"].duplicated().sum()
        if duplicates > 0:
            issues.append(f"Found {duplicates} duplicate patient IDs")
    
    # Check for null values in critical columns
    if "patient_id" in df.columns:
        null_ids = df["patient_id"].isnull().sum()
        if null_ids > 0:
            issues.append(f"Found {null_ids} null patient IDs")
    
    if "ppg" in df.columns:
        null_ppg = df["ppg"].isnull().sum()
        if null_ppg > 0:
            issues.append(f"Found {null_ppg} null PPG values")
    
    is_valid = len(issues) == 0
    return is_valid, issues


if __name__ == "__main__":
    # Test utilities
    print("Testing PPG parsing and validation...")
    
    # Test valid signal
    test_signal = "[" + ",".join([str(np.sin(i/10)) for i in range(1000)]) + "]"
    parsed = parse_ppg(test_signal)
    
    if parsed is not None:
        print(f"✅ Parsed signal: shape={parsed.shape}")
        
        normalized = normalize_signal(parsed)
        print(f"✅ Normalized signal: range=[{normalized.min():.3f}, {normalized.max():.3f}]")
        
        quality = assess_signal_quality(parsed)
        print(f"✅ Quality assessment: {quality}")
    else:
        print("❌ Failed to parse signal")
