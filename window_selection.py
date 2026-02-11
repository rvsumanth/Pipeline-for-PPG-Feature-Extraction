# window_selection.py
"""
Advanced window selection module for PPG signals.
Implements multiple strategies for selecting optimal signal segments.
"""

import numpy as np
import neurokit2 as nk
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass

from config import (
    SAMPLING_RATE,
    WINDOW_DURATION_SEC,
    WINDOW_STEP_SEC,
    MIN_PEAKS_REQUIRED,
    get_logger
)

logger = get_logger(__name__)


@dataclass
class WindowQualityMetrics:
    """Container for window quality metrics."""
    score: float
    num_peaks: int
    rr_std: float
    rr_mean: float
    snr: float
    peak_uniformity: float
    start_idx: int
    end_idx: int


class WindowSelector:
    """
    Advanced window selection for PPG signals.
    Uses multiple quality metrics to find the best segment.
    """
    
    def __init__(
        self,
        window_sec: int = WINDOW_DURATION_SEC,
        step_sec: int = WINDOW_STEP_SEC,
        min_peaks: int = MIN_PEAKS_REQUIRED
    ):
        """
        Initialize window selector.
        
        Args:
            window_sec: Window duration in seconds
            step_sec: Step size for sliding window in seconds
            min_peaks: Minimum required peaks for valid window
        """
        self.window_sec = window_sec
        self.step_sec = step_sec
        self.min_peaks = min_peaks
        
    def calculate_peak_uniformity(self, peaks: np.ndarray) -> float:
        """
        Calculate how uniformly distributed peaks are.
        
        Args:
            peaks: Array of peak indices
        
        Returns:
            Uniformity score (higher is better)
        """
        if len(peaks) < 3:
            return 0.0
        
        try:
            rr_intervals = np.diff(peaks)
            cv = np.std(rr_intervals) / (np.mean(rr_intervals) + 1e-10)  # Coefficient of variation
            uniformity = 1.0 / (1.0 + cv)  # Normalized to [0, 1]
            return uniformity
        except Exception:
            return 0.0
    
    def estimate_snr(self, segment: np.ndarray, fs: int) -> float:
        """
        Quick SNR estimation for window quality assessment.
        
        Args:
            segment: Signal segment
            fs: Sampling frequency
        
        Returns:
            Estimated SNR in dB
        """
        try:
            # Simple SNR based on signal variance vs high-frequency noise
            # High-pass filter to isolate noise
            from scipy.signal import butter, filtfilt
            
            nyquist = fs / 2
            high_cutoff = 15.0 / nyquist  # Frequencies above 15 Hz are likely noise
            
            b, a = butter(4, high_cutoff, btype='high')
            noise = filtfilt(b, a, segment)
            
            signal_power = np.var(segment)
            noise_power = np.var(noise)
            
            if noise_power < 1e-10:
                return 50.0  # Very high SNR
            
            snr_db = 10 * np.log10(signal_power / noise_power)
            return max(snr_db, 0.0)
        except Exception:
            return 0.0
    
    def evaluate_window(
        self,
        segment: np.ndarray,
        fs: int,
        start_idx: int
    ) -> Optional[WindowQualityMetrics]:
        """
        Evaluate quality of a signal window.
        
        Args:
            segment: Signal segment to evaluate
            fs: Sampling frequency
            start_idx: Starting index of segment
        
        Returns:
            WindowQualityMetrics object or None if evaluation fails
        """
        # Reject flat or invalid signals
        if np.std(segment) < 1e-6:
            return None
        
        try:
            # Peak detection
            _, info = nk.ppg_process(
                segment,
                sampling_rate=fs,
                method="elgendi"
            )
            
            peaks = info.get("PPG_Peaks", [])
            
            if peaks is None or len(peaks) < self.min_peaks:
                return None
            
            # Calculate RR intervals
            rr = np.diff(peaks) / fs
            
            if len(rr) == 0:
                return None
            
            rr_mean = np.mean(rr)
            rr_std = np.std(rr)
            
            # Validate physiological plausibility (HR between 40-200 bpm)
            hr_bpm = 60.0 / rr_mean
            if hr_bpm < 40 or hr_bpm > 200:
                logger.debug(f"Implausible heart rate: {hr_bpm:.1f} bpm")
                return None
            
            # Calculate quality metrics
            peak_uniformity = self.calculate_peak_uniformity(peaks)
            snr = self.estimate_snr(segment, fs)
            
            # Composite quality score
            # Weight different factors
            score = (
                len(peaks) * 0.3 +                    # More peaks is better
                peak_uniformity * 100 * 0.3 +         # Uniform peaks are better
                (1.0 / (1.0 + rr_std)) * 50 * 0.2 +  # Lower RR variability is better
                snr * 0.2                             # Higher SNR is better
            )
            
            return WindowQualityMetrics(
                score=score,
                num_peaks=len(peaks),
                rr_std=rr_std,
                rr_mean=rr_mean,
                snr=snr,
                peak_uniformity=peak_uniformity,
                start_idx=start_idx,
                end_idx=start_idx + len(segment)
            )
        
        except Exception as e:
            logger.debug(f"Window evaluation failed: {e}")
            return None
    
    def select_best_window(
        self,
        ppg: np.ndarray,
        fs: int
    ) -> Optional[Tuple[np.ndarray, WindowQualityMetrics]]:
        """
        Select best window from signal using sliding window approach.
        
        Args:
            ppg: Full PPG signal
            fs: Sampling frequency
        
        Returns:
            Tuple of (best_window, quality_metrics) or (None, None) if no valid window found
        """
        win_len = self.window_sec * fs
        step = self.step_sec * fs
        
        if len(ppg) < win_len:
            logger.warning(f"Signal too short for window selection: {len(ppg)} < {win_len}")
            return None, None
        
        best_metrics: Optional[WindowQualityMetrics] = None
        candidate_windows: List[WindowQualityMetrics] = []
        
        # Evaluate all windows
        for start in range(0, len(ppg) - win_len + 1, step):
            segment = ppg[start:start + win_len]
            
            metrics = self.evaluate_window(segment, fs, start)
            
            if metrics is not None:
                candidate_windows.append(metrics)
                
                if best_metrics is None or metrics.score > best_metrics.score:
                    best_metrics = metrics
        
        if best_metrics is None:
            logger.warning("No valid windows found in signal")
            return None, None
        
        # Extract best window
        best_window = ppg[best_metrics.start_idx:best_metrics.end_idx]
        
        logger.debug(
            f"Selected window: score={best_metrics.score:.2f}, "
            f"peaks={best_metrics.num_peaks}, "
            f"SNR={best_metrics.snr:.2f}dB, "
            f"uniformity={best_metrics.peak_uniformity:.3f}"
        )
        
        return best_window, best_metrics


def select_best_2min_window(
    ppg: np.ndarray,
    fs: int,
    window_sec: int = WINDOW_DURATION_SEC,
    step_sec: int = WINDOW_STEP_SEC
) -> Optional[np.ndarray]:
    """
    Select best 2-minute PPG window (backward compatible function).
    
    Args:
        ppg: Full PPG signal
        fs: Sampling frequency
        window_sec: Window duration in seconds
        step_sec: Step size in seconds
    
    Returns:
        Best window as numpy array or None if selection fails
    """
    selector = WindowSelector(window_sec=window_sec, step_sec=step_sec)
    best_window, _ = selector.select_best_window(ppg, fs)
    return best_window


def select_multiple_windows(
    ppg: np.ndarray,
    fs: int,
    n_windows: int = 3,
    window_sec: int = WINDOW_DURATION_SEC,
    overlap_threshold: float = 0.5
) -> List[Tuple[np.ndarray, WindowQualityMetrics]]:
    """
    Select multiple non-overlapping high-quality windows.
    
    Args:
        ppg: Full PPG signal
        fs: Sampling frequency
        n_windows: Number of windows to select
        window_sec: Window duration in seconds
        overlap_threshold: Maximum allowed overlap ratio
    
    Returns:
        List of (window, metrics) tuples
    """
    selector = WindowSelector(window_sec=window_sec)
    win_len = window_sec * fs
    
    if len(ppg) < win_len:
        return []
    
    # Evaluate all possible windows
    all_windows = []
    step = selector.step_sec * fs
    
    for start in range(0, len(ppg) - win_len + 1, step):
        segment = ppg[start:start + win_len]
        metrics = selector.evaluate_window(segment, fs, start)
        
        if metrics is not None:
            all_windows.append((segment, metrics))
    
    if not all_windows:
        return []
    
    # Sort by quality score
    all_windows.sort(key=lambda x: x[1].score, reverse=True)
    
    # Select non-overlapping windows
    selected = []
    selected_ranges = []
    
    for window, metrics in all_windows:
        if len(selected) >= n_windows:
            break
        
        # Check overlap with already selected windows
        overlaps = False
        for start, end in selected_ranges:
            overlap_start = max(metrics.start_idx, start)
            overlap_end = min(metrics.end_idx, end)
            overlap_len = max(0, overlap_end - overlap_start)
            overlap_ratio = overlap_len / win_len
            
            if overlap_ratio > overlap_threshold:
                overlaps = True
                break
        
        if not overlaps:
            selected.append((window, metrics))
            selected_ranges.append((metrics.start_idx, metrics.end_idx))
    
    return selected


if __name__ == "__main__":
    # Test window selection
    print("Testing window selection...")
    
    # Generate synthetic PPG signal
    duration = 300  # 5 minutes
    fs = 65
    t = np.linspace(0, duration, duration * fs)
    
    # Simulate PPG with some noise
    hr = 70  # bpm
    ppg_clean = np.sin(2 * np.pi * hr / 60 * t)
    ppg_noisy = ppg_clean + 0.1 * np.random.randn(len(t))
    
    selector = WindowSelector(window_sec=120, step_sec=30)
    best_window, metrics = selector.select_best_window(ppg_noisy, fs)
    
    if best_window is not None:
        print(f"✅ Selected window: {len(best_window)} samples")
        print(f"   Score: {metrics.score:.2f}")
        print(f"   Peaks: {metrics.num_peaks}")
        print(f"   SNR: {metrics.snr:.2f} dB")
    else:
        print("❌ No valid window found")
