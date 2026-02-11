# config.py
"""
Configuration module for PPG feature extraction pipeline.
Contains all constants, paths, and validation logic.
"""

import os
from pathlib import Path
from typing import Dict, Any
import logging

# =========================
# Logging Configuration
# =========================
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

# =========================
# Signal Processing Parameters
# =========================
SAMPLING_RATE = 125  # Hz
MIN_SIGNAL_LENGTH = 3 * SAMPLING_RATE  # minimum 3 seconds
MAX_SIGNAL_LENGTH = 3600 * SAMPLING_RATE  # maximum 1 hour (sanity check)

# Window selection parameters
WINDOW_DURATION_SEC = 120  # 2 minutes
WINDOW_STEP_SEC = 30  # 30 second sliding window
MIN_PEAKS_REQUIRED = 30  # minimum peaks for valid segment

# Signal quality thresholds
MIN_SIGNAL_STD = 1e-6  # minimum standard deviation
MIN_SNR_DB = 5.0  # minimum signal-to-noise ratio in dB
MAX_ALLOWED_NAN_RATIO = 0.05  # maximum 5% NaN values

# =========================
# File Paths
# =========================
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
CHECKPOINT_DIR = Path("checkpoints")

# Create directories
for directory in [DATA_DIR, OUTPUT_DIR, CHECKPOINT_DIR, LOG_DIR]:
    directory.mkdir(exist_ok=True)

INPUT_CSV = DATA_DIR / "all_patients_ppg_2.csv"
OUTPUT_CSV = OUTPUT_DIR / "ppg_features_final.csv"
CHECKPOINT_FILE = CHECKPOINT_DIR / "processing_checkpoint.pkl"
ERROR_LOG_CSV = OUTPUT_DIR / "error_log.csv"
FINAL_OUTPUT_CSV = OUTPUT_DIR / "ppg_features_cleaned_uniform.csv"

# =========================
# Feature Extraction Configuration
# =========================
FEATURE_EXTRACTORS = {
    "neurokit": True,
    "pyppg": True,
    "statistical": True,
    "frequency_domain": True,
    "time_domain": True,
}

# Parallel processing
USE_MULTIPROCESSING = True
N_JOBS = -1  # -1 means use all available cores
CHUNK_SIZE = 100  # number of samples per chunk for batch processing

# =========================
# Data Validation
# =========================
REQUIRED_COLUMNS = ["patient_id", "ppg"]
PATIENT_ID_PATTERN = r"^p\d{7}$"  # e.g., p0100023

# =========================
# Error Handling
# =========================
MAX_RETRIES = 3
CONTINUE_ON_ERROR = True
SAVE_FAILED_SAMPLES = True

# =========================
# Output Configuration
# =========================
SAVE_INTERMEDIATE_RESULTS = True
CHECKPOINT_FREQUENCY = 100  # save checkpoint every N samples
COMPRESS_OUTPUT = False  # set to True for large datasets


class ConfigValidator:
    """Validates configuration parameters."""
    
    @staticmethod
    def validate() -> Dict[str, Any]:
        """
        Validate all configuration parameters.
        
        Returns:
            Dict containing validation results
        """
        issues = []
        
        # Validate sampling rate
        if SAMPLING_RATE <= 0:
            issues.append("SAMPLING_RATE must be positive")
        
        # Validate signal lengths
        if MIN_SIGNAL_LENGTH >= MAX_SIGNAL_LENGTH:
            issues.append("MIN_SIGNAL_LENGTH must be less than MAX_SIGNAL_LENGTH")
        
        # Validate window parameters
        if WINDOW_DURATION_SEC <= 0:
            issues.append("WINDOW_DURATION_SEC must be positive")
        
        if WINDOW_STEP_SEC <= 0 or WINDOW_STEP_SEC > WINDOW_DURATION_SEC:
            issues.append("WINDOW_STEP_SEC must be positive and <= WINDOW_DURATION_SEC")
        
        # Validate thresholds
        if not (0 <= MAX_ALLOWED_NAN_RATIO <= 1):
            issues.append("MAX_ALLOWED_NAN_RATIO must be between 0 and 1")
        
        # Validate file paths
        if not INPUT_CSV.exists() and os.getenv("SKIP_INPUT_CHECK") != "true":
            issues.append(f"Input file not found: {INPUT_CSV}")
        
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "config": {
                "sampling_rate": SAMPLING_RATE,
                "min_signal_length": MIN_SIGNAL_LENGTH,
                "window_duration": WINDOW_DURATION_SEC,
                "enabled_extractors": [k for k, v in FEATURE_EXTRACTORS.items() if v]
            }
        }


def get_logger(name: str) -> logging.Logger:
    """
    Get or create a logger with standard configuration.
    
    Args:
        name: Logger name (typically __name__)
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        logger.setLevel(getattr(logging, LOG_LEVEL))
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter(LOG_FORMAT)
        console_handler.setFormatter(console_formatter)
        
        # File handler
        file_handler = logging.FileHandler(LOG_DIR / "pipeline.log")
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(LOG_FORMAT)
        file_handler.setFormatter(file_formatter)
        
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
    
    return logger


if __name__ == "__main__":
    # Validate configuration on import
    validation_result = ConfigValidator.validate()
    if not validation_result["valid"]:
        print("⚠️  Configuration Validation Failed:")
        for issue in validation_result["issues"]:
            print(f"  - {issue}")
    else:
        print("✅ Configuration validated successfully")
        print(f"Configuration: {validation_result['config']}")
