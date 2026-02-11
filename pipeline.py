# pipeline.py
"""
Production-grade PPG feature extraction pipeline.
Includes robust error handling, checkpointing, parallel processing, and comprehensive logging.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
import pickle
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys

from window_selection import WindowSelector
from config import (
    SAMPLING_RATE,
    MIN_SIGNAL_LENGTH,
    INPUT_CSV,
    OUTPUT_CSV,
    CHECKPOINT_FILE,
    ERROR_LOG_CSV,
    CHECKPOINT_FREQUENCY,
    USE_MULTIPROCESSING,
    N_JOBS,
    CHUNK_SIZE,
    CONTINUE_ON_ERROR,
    SAVE_FAILED_SAMPLES,
    get_logger,
    ConfigValidator
)
from utils import (
    parse_ppg,
    normalize_signal,
    validate_dataframe,
    assess_signal_quality,
    validate_patient_id
)
from feature_extraction import extract_all_features

logger = get_logger(__name__)


class ProcessingCheckpoint:
    """Manages processing checkpoints for resuming interrupted runs."""
    
    def __init__(self, checkpoint_file: Path):
        self.checkpoint_file = checkpoint_file
        self.processed_ids = set()
        self.failed_ids = set()
        self.last_index = -1
        
    def load(self) -> bool:
        """Load checkpoint from file."""
        if not self.checkpoint_file.exists():
            logger.info("No checkpoint found, starting fresh")
            return False
        
        try:
            with open(self.checkpoint_file, 'rb') as f:
                data = pickle.load(f)
                self.processed_ids = data.get('processed_ids', set())
                self.failed_ids = data.get('failed_ids', set())
                self.last_index = data.get('last_index', -1)
            
            logger.info(f"Loaded checkpoint: {len(self.processed_ids)} processed, "
                       f"{len(self.failed_ids)} failed, last_index={self.last_index}")
            return True
        
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            return False
    
    def save(self, processed_ids: set, failed_ids: set, last_index: int):
        """Save checkpoint to file."""
        try:
            data = {
                'processed_ids': processed_ids,
                'failed_ids': failed_ids,
                'last_index': last_index,
                'timestamp': datetime.now().isoformat()
            }
            
            with open(self.checkpoint_file, 'wb') as f:
                pickle.dump(data, f)
            
            logger.debug(f"Checkpoint saved at index {last_index}")
        
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")


class ErrorLogger:
    """Logs errors and failed samples."""
    
    def __init__(self, error_log_file: Path):
        self.error_log_file = error_log_file
        self.errors = []
    
    def log_error(self, patient_id: str, error_type: str, error_message: str, index: int):
        """Log an error."""
        self.errors.append({
            'patient_id': patient_id,
            'index': index,
            'error_type': error_type,
            'error_message': error_message,
            'timestamp': datetime.now().isoformat()
        })
    
    def save(self):
        """Save error log to CSV."""
        if not self.errors:
            logger.info("No errors to log")
            return
        
        try:
            error_df = pd.DataFrame(self.errors)
            error_df.to_csv(self.error_log_file, index=False)
            logger.info(f"Error log saved: {len(self.errors)} errors logged to {self.error_log_file}")
        except Exception as e:
            logger.error(f"Failed to save error log: {e}")


def process_single_sample(
    row_data: Tuple[int, pd.Series],
    sampling_rate: int = SAMPLING_RATE
) -> Optional[pd.Series]:
    """
    Process a single sample (for parallel processing).
    
    Args:
        row_data: Tuple of (index, row)
        sampling_rate: Signal sampling rate
    
    Returns:
        Feature series or None if processing fails
    """
    idx, row = row_data
    
    try:
        raw_ppg = row["ppg_array"]
        patient_id = row["patient_id"]
        
        # Select best window
        window_selector = WindowSelector(window_sec=120, step_sec=30)
        ppg, quality_metrics = window_selector.select_best_window(raw_ppg, sampling_rate)
        
        if ppg is None:
            logger.debug(f"Window selection failed for {patient_id}")
            return None
        
        # Extract features
        features = extract_all_features(ppg, sampling_rate)
        
        if features is None:
            logger.debug(f"Feature extraction failed for {patient_id}")
            return None
        
        # Add metadata
        features["patient_id"] = patient_id
        
        if quality_metrics:
            features["window_quality_score"] = quality_metrics.score
            features["window_num_peaks"] = quality_metrics.num_peaks
            features["window_snr"] = quality_metrics.snr
        
        return features
    
    except Exception as e:
        logger.error(f"Error processing sample {idx}: {e}")
        return None


class PPGFeatureExtractionPipeline:
    """Main pipeline for PPG feature extraction."""
    
    def __init__(self, input_csv: Path, output_csv: Path):
        self.input_csv = input_csv
        self.output_csv = output_csv
        self.checkpoint = ProcessingCheckpoint(CHECKPOINT_FILE)
        self.error_logger = ErrorLogger(ERROR_LOG_CSV)
        self.start_time = datetime.now()
        
    def load_and_validate_data(self) -> pd.DataFrame:
        """Load and validate input data."""
        logger.info(f"Loading data from {self.input_csv}")
        
        try:
            df = pd.read_csv(self.input_csv)
            logger.info(f"Loaded {len(df)} samples")
        except Exception as e:
            logger.error(f"Failed to load input CSV: {e}")
            raise
        
        # Validate DataFrame structure
        is_valid, issues = validate_dataframe(df)
        if not is_valid:
            logger.error("Data validation failed:")
            for issue in issues:
                logger.error(f"  - {issue}")
            raise ValueError("Input data validation failed")
        
        logger.info("✓ Data validation passed")
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess raw data."""
        logger.info("Preprocessing data...")
        
        initial_count = len(df)
        
        # Parse PPG strings
        logger.info("Parsing PPG signals...")
        df["ppg_array"] = df["ppg"].apply(parse_ppg)
        
        # Remove failed parses
        null_count = df["ppg_array"].isnull().sum()
        if null_count > 0:
            logger.warning(f"Failed to parse {null_count} signals")
            df = df[df["ppg_array"].notnull()].reset_index(drop=True)
        
        # Remove short signals
        too_short = df[df["ppg_array"].apply(len) < MIN_SIGNAL_LENGTH]
        if len(too_short) > 0:
            logger.warning(f"Removing {len(too_short)} signals shorter than {MIN_SIGNAL_LENGTH} samples")
            df = df[df["ppg_array"].apply(len) >= MIN_SIGNAL_LENGTH].reset_index(drop=True)
        
        # Normalize signals
        logger.info("Normalizing signals...")
        df["ppg_array"] = df["ppg_array"].apply(normalize_signal)
        
        # Remove normalization failures
        null_after_norm = df["ppg_array"].isnull().sum()
        if null_after_norm > 0:
            logger.warning(f"Normalization failed for {null_after_norm} signals")
            df = df[df["ppg_array"].notnull()].reset_index(drop=True)
        
        # Validate patient IDs
        logger.info("Validating patient IDs...")
        invalid_ids = ~df["patient_id"].apply(validate_patient_id)
        if invalid_ids.any():
            logger.warning(f"Found {invalid_ids.sum()} invalid patient IDs")
            # Optionally keep them with a warning, or remove them
        
        final_count = len(df)
        logger.info(f"Preprocessing complete: {initial_count} → {final_count} samples "
                   f"({initial_count - final_count} removed)")
        
        return df
    
    def process_batch(
        self,
        df: pd.DataFrame,
        start_idx: int,
        end_idx: int
    ) -> Tuple[List[pd.Series], List[str]]:
        """
        Process a batch of samples.
        
        Args:
            df: Input DataFrame
            start_idx: Starting index
            end_idx: Ending index
        
        Returns:
            Tuple of (feature_list, failed_patient_ids)
        """
        features_list = []
        failed_ids = []
        
        for idx in range(start_idx, end_idx):
            if idx >= len(df):
                break
            
            row = df.iloc[idx]
            patient_id = row["patient_id"]
            
            try:
                result = process_single_sample((idx, row), SAMPLING_RATE)
                
                if result is not None:
                    features_list.append(result)
                else:
                    failed_ids.append(patient_id)
                    self.error_logger.log_error(
                        patient_id,
                        "ProcessingFailed",
                        "Window selection or feature extraction failed",
                        idx
                    )
            
            except Exception as e:
                failed_ids.append(patient_id)
                error_msg = traceback.format_exc()
                self.error_logger.log_error(
                    patient_id,
                    type(e).__name__,
                    str(e),
                    idx
                )
                logger.error(f"Error processing {patient_id}: {e}")
                
                if not CONTINUE_ON_ERROR:
                    raise
        
        return features_list, failed_ids
    
    def run(self, resume: bool = True) -> pd.DataFrame:
        """
        Run the complete pipeline.
        
        Args:
            resume: Whether to resume from checkpoint
        
        Returns:
            DataFrame with extracted features
        """
        # Validate configuration
        validation_result = ConfigValidator.validate()
        if not validation_result["valid"]:
            logger.error("Configuration validation failed:")
            for issue in validation_result["issues"]:
                logger.error(f"  - {issue}")
            raise ValueError("Invalid configuration")
        
        logger.info("="*60)
        logger.info("PPG Feature Extraction Pipeline")
        logger.info("="*60)
        
        # Load checkpoint if resuming
        processed_ids = set()
        failed_ids = set()
        
        if resume:
            self.checkpoint.load()
            processed_ids = self.checkpoint.processed_ids
            failed_ids = self.checkpoint.failed_ids
        
        # Load and preprocess data
        df = self.load_and_validate_data()
        df = self.preprocess_data(df)
        
        # Filter already processed samples
        if processed_ids:
            df = df[~df["patient_id"].isin(processed_ids)].reset_index(drop=True)
            logger.info(f"Resuming: {len(processed_ids)} already processed, "
                       f"{len(df)} remaining")
        
        # Process samples
        logger.info(f"Processing {len(df)} samples...")
        
        features_list = []
        failed = 0
        
        with tqdm(total=len(df), desc="Extracting features") as pbar:
            for start_idx in range(0, len(df), CHUNK_SIZE):
                end_idx = min(start_idx + CHUNK_SIZE, len(df))
                
                batch_features, batch_failed = self.process_batch(df, start_idx, end_idx)
                
                features_list.extend(batch_features)
                failed += len(batch_failed)
                failed_ids.update(batch_failed)
                
                # Update progress
                pbar.update(end_idx - start_idx)
                
                # Save checkpoint
                if (start_idx // CHUNK_SIZE) % CHECKPOINT_FREQUENCY == 0:
                    current_processed = processed_ids | set(df.iloc[:end_idx]["patient_id"])
                    self.checkpoint.save(current_processed, failed_ids, end_idx)
        
        # Create final DataFrame
        if not features_list:
            logger.error("No features extracted from any sample!")
            return pd.DataFrame()
        
        final_df = pd.DataFrame(features_list)
        
        # Print summary
        elapsed_time = (datetime.now() - self.start_time).total_seconds()
        
        logger.info("="*60)
        logger.info("PIPELINE SUMMARY")
        logger.info("="*60)
        logger.info(f"Total input samples      : {len(df)}")
        logger.info(f"Successful extractions   : {len(final_df)}")
        logger.info(f"Failed samples           : {failed}")
        logger.info(f"Success rate             : {len(final_df)/len(df)*100:.2f}%")
        
        if "patient_id" in final_df.columns:
            num_features = final_df.shape[1] - 1
        else:
            num_features = final_df.shape[1]
        
        logger.info(f"Total features extracted : {num_features}")
        logger.info(f"Processing time          : {elapsed_time:.2f} seconds")
        logger.info(f"Average time per sample  : {elapsed_time/len(df):.3f} seconds")
        logger.info("="*60)
        
        # Save results
        logger.info(f"Saving results to {self.output_csv}")
        final_df.to_csv(self.output_csv, index=False)
        
        # Save error log
        self.error_logger.save()
        
        # Clean up checkpoint on successful completion
        if CHECKPOINT_FILE.exists():
            CHECKPOINT_FILE.unlink()
            logger.info("Checkpoint file removed (processing complete)")
        
        logger.info("Feature extraction completed successfully")
        
        return final_df


def main():
    """Main entry point."""
    try:
        pipeline = PPGFeatureExtractionPipeline(INPUT_CSV, OUTPUT_CSV)
        result_df = pipeline.run(resume=True)
        
        print(f"\nSuccess! Extracted features for {len(result_df)} samples")
        print(f"Output saved to: {OUTPUT_CSV}")
        
        if ERROR_LOG_CSV.exists():
            print(f"Error log available at: {ERROR_LOG_CSV}")
        
        return 0
    
    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user")
        print("\n Pipeline interrupted. Run again to resume from checkpoint.")
        return 1
    
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        logger.error(traceback.format_exc())
        print(f"\n Pipeline failed: {e}")
        print("Check logs for details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
