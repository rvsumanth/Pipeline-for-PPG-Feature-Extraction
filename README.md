# PPG Feature Extraction Pipeline

A production-grade, industry-standard pipeline for extracting features from photoplethysmography (PPG) signals.

## Features

### 🎯 Core Capabilities
- **Robust Signal Processing**: Advanced preprocessing with normalization, outlier detection, and quality assessment
- **Multi-Method Feature Extraction**: Combines NeuroKit2, pyPPG, statistical, frequency-domain, and time-domain features
- **Intelligent Window Selection**: Automatically selects the highest-quality 2-minute segments from longer recordings
- **Error Resilience**: Comprehensive error handling with detailed logging and checkpointing
- **Resumable Processing**: Checkpoint system allows resuming interrupted runs
- **Parallel Processing**: Optional multiprocessing support for faster execution

### 📊 Quality Assurance
- Signal-to-noise ratio (SNR) calculation
- Peak detection quality metrics
- Signal stationarity assessment
- Automatic outlier removal
- Comprehensive data validation

### 🔧 Production Features
- Configurable parameters via `config.py`
- Detailed logging system
- Error tracking and reporting
- Progress monitoring with tqdm
- Checkpoint/resume functionality
- Industry-standard code structure

## Installation

```bash
# Clone or download the repository
cd ppg-feature-extraction

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
from pipeline import PPGFeatureExtractionPipeline
from dataset_preparation import DatasetPreprocessor

# Step 1: Extract features
pipeline = PPGFeatureExtractionPipeline(
    input_csv="data/all_patients_ppg_2.csv",
    output_csv="output/ppg_features_final.csv"
)
results = pipeline.run(resume=True)

# Step 2: Prepare for ML
preprocessor = DatasetPreprocessor()
df_cleaned, df_balanced = preprocessor.run()
```

### Command Line

```bash
# Extract features
python pipeline.py

# Prepare dataset
python dataset_preparation.py

# Or run both
make pipeline
```

## Input Data Format

The input CSV must contain the following columns:

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `patient_id` | string | Unique patient identifier | `p0100023` |
| `ppg` | string | PPG signal as string list | `"[0.234, 0.327, ...]"` |

Example:
```csv
patient_id,ppg
p0100023,"[0.234235533, 0.32764823, 0.12376836, ...]"
p0100024,"[0.445123456, 0.55123456, 0.23456789, ...]"
```

## Configuration

Edit `config.py` to customize the pipeline:

```python
# Signal processing parameters
SAMPLING_RATE = 65  # Hz
MIN_SIGNAL_LENGTH = 3 * SAMPLING_RATE  # minimum 3 seconds
WINDOW_DURATION_SEC = 120  # 2 minutes
WINDOW_STEP_SEC = 30  # sliding window step

# Quality thresholds
MIN_SIGNAL_STD = 1e-6
MIN_SNR_DB = 5.0
MAX_ALLOWED_NAN_RATIO = 0.05

# Processing options
USE_MULTIPROCESSING = True
N_JOBS = -1  # use all CPU cores
CHUNK_SIZE = 100
CHECKPOINT_FREQUENCY = 100

# Feature extraction
FEATURE_EXTRACTORS = {
    "neurokit": True,
    "pyppg": True,
    "statistical": True,
    "frequency_domain": True,
    "time_domain": True,
}
```

## Output

### Feature DataFrame

The output CSV contains extracted features plus metadata:

```
patient_id, nk_HRV_RMSSD, nk_HRV_MeanNN, ppg_feature1, stat_mean, stat_std, ...
p0100023, 42.5, 800.2, 1.23, 0.456, 0.089, ...
```

### Logs

- **Console output**: Real-time progress and summary statistics
- **Log file**: `logs/pipeline.log` - Detailed execution log
- **Error log**: `output/error_log.csv` - Failed samples with error details

### Checkpoints

- **Checkpoint file**: `checkpoints/processing_checkpoint.pkl`
- Automatically saved every N samples
- Enables resuming interrupted runs
- Deleted on successful completion

## Advanced Usage

### Custom Feature Extraction

```python
from feature_extraction import extract_all_features

# Extract features from a single signal
features = extract_all_features(
    ppg=ppg_array,
    fs=65,
    enabled_extractors={
        "neurokit": True,
        "statistical": True,
        "frequency_domain": False,  # disable
    }
)
```

### Signal Quality Assessment

```python
from utils import assess_signal_quality

quality_metrics = assess_signal_quality(ppg_array, fs=65)

if quality_metrics["is_valid"]:
    print(f"Signal quality: SNR={quality_metrics['snr_db']:.2f} dB")
else:
    print(f"Quality issues: {quality_metrics['issues']}")
```

### Window Selection Strategies

```python
from window_selection import WindowSelector, select_multiple_windows

# Single best window
selector = WindowSelector(window_sec=120, step_sec=30)
best_window, metrics = selector.select_best_window(ppg, fs=65)

# Multiple non-overlapping windows
windows = select_multiple_windows(
    ppg, 
    fs=65, 
    n_windows=3,
    overlap_threshold=0.5
)
```

## Project Structure

```
ppg-feature-extraction/
├── config.py                    # Configuration and constants
├── pipeline.py                  # Main pipeline orchestration
├── feature_extraction.py        # Feature extraction modules
├── window_selection.py          # Signal window selection
├── utils.py                     # Utility functions
├── dataset_preparation.py       # ML dataset preprocessing
├── requirements.txt             # Python dependencies
├── README.md                    # Documentation
├── DATASET_PREPARATION.md       # Dataset prep documentation
├── data/                        # Input data directory
│   └── all_patients_ppg_2.csv
├── output/                      # Output directory
│   ├── ppg_features_final.csv
│   ├── ppg_features_cleaned.csv
│   ├── ppg_features_balanced.csv
│   └── error_log.csv
├── logs/                        # Log files
│   └── pipeline.log
└── checkpoints/                 # Processing checkpoints
    └── processing_checkpoint.pkl
```

## Error Handling

The pipeline includes comprehensive error handling:

1. **Data Validation**: Checks input format and quality before processing
2. **Signal Quality**: Filters out low-quality signals automatically
3. **Graceful Degradation**: Continues processing even if some extractions fail
4. **Error Logging**: Records all failures with detailed error messages
5. **Checkpointing**: Saves progress to resume from failures

### Resuming After Failure

If the pipeline is interrupted:

```bash
# Simply run again - it will automatically resume
python pipeline.py
```

The pipeline will:
- Load the checkpoint
- Skip already processed samples
- Continue from where it left off

## Performance

Typical performance on a modern laptop (Intel i7, 16GB RAM):

- **Processing speed**: ~0.5-2 seconds per sample
- **Memory usage**: ~500MB-2GB (depending on batch size)
- **Throughput**: ~1,800-7,200 samples/hour

For large datasets (>10,000 samples):
- Enable multiprocessing in `config.py`
- Adjust `CHUNK_SIZE` based on available memory
- Consider processing in batches

## Best Practices

### Data Preparation
1. Ensure consistent sampling rate across all signals
2. Remove obvious artifacts before pipeline processing
3. Validate patient IDs follow the expected format (`p#######`)

### Configuration
1. Start with default settings
2. Adjust quality thresholds based on your data
3. Enable only needed feature extractors
4. Use checkpointing for large datasets

### Monitoring
1. Check `logs/pipeline.log` for detailed execution info
2. Review `error_log.csv` for patterns in failures
3. Monitor success rate (should be >80% for good data)

## Troubleshooting

### Common Issues

**Issue**: "Failed to parse PPG string"
- **Cause**: Invalid JSON/list format in CSV
- **Solution**: Ensure PPG column contains valid Python list strings

**Issue**: "Signal too short"
- **Cause**: Signal length < minimum required
- **Solution**: Lower `MIN_SIGNAL_LENGTH` or provide longer recordings

**Issue**: "No valid windows found"
- **Cause**: Poor signal quality
- **Solution**: Check signal quality, adjust `MIN_SNR_DB` threshold

**Issue**: Out of memory
- **Cause**: Processing too many samples in parallel
- **Solution**: Reduce `CHUNK_SIZE` or disable multiprocessing

## Testing

Run the test suite:

```bash
# Test individual modules
python config.py
python utils.py
python window_selection.py
python feature_extraction.py

# Run full pipeline on test data
python pipeline.py
```

## Contributing

To contribute improvements:

1. Follow PEP 8 style guidelines
2. Add comprehensive docstrings
3. Include error handling
4. Add logging statements
5. Update README if adding features

## License

[Specify your license here]

## Citation

If you use this pipeline in research, please cite:

```bibtex
@software{ppg_feature_extraction,
  title={PPG Feature Extraction Pipeline},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/ppg-feature-extraction}
}
```

## Contact

For questions or issues, please contact [your email] or open an issue on GitHub.

## Changelog

### Version 2.0.0 (Current)
- ✨ Complete rewrite with production-grade architecture
- ✨ Added checkpointing and resume functionality
- ✨ Comprehensive error handling and logging
- ✨ Multi-method feature extraction
- ✨ Advanced signal quality assessment
- ✨ Parallel processing support
- 📚 Extensive documentation

### Version 1.0.0
- Initial release with basic feature extraction
