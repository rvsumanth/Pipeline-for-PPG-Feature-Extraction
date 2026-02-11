# Dataset Preparation Module

## Overview

The `dataset_preparation.py` module provides production-grade preprocessing for the PPG Feature Extraction Pipeline. It prepares extracted features for machine learning by cleaning, scaling, and balancing the dataset.

## Features

### ✅ Comprehensive Data Cleaning
- **Null column removal**: Drops entirely empty columns
- **Alpha2 feature removal**: Removes fractal alpha2 features
- **Low variance filtering**: Eliminates features with near-zero variance
- **Correlation reduction**: Removes highly correlated features (>0.95)
- **Non-feature cleanup**: Drops ID columns and metadata

### 💧 Missing Value Handling
- Drops columns with >30% missing values
- Imputes remaining missing values using median
- Preserves data integrity

### 📊 Feature Scaling
- StandardScaler normalization
- Zero mean, unit variance
- Label preservation (not scaled)

### ⚖️ Class Balancing
- Automatic imbalance detection
- SMOTE over-sampling (preferred)
- Random under-sampling (fallback)
- Configurable threshold (default: 1.5 ratio)

## Requirements

```bash
pip install pandas numpy scikit-learn imbalanced-learn
```

Or install from `requirements.txt`:
```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
from dataset_preparation import DatasetPreprocessor

# Initialize preprocessor
preprocessor = DatasetPreprocessor()

# Run complete pipeline
df_cleaned, df_balanced = preprocessor.run()

print(f"Cleaned: {df_cleaned.shape}")
print(f"Balanced: {df_balanced.shape}")
```

### Command Line

```bash
python dataset_preparation.py
```

## Input Requirements

### Expected Input File
- **Location**: `output/ppg_features_final.csv`
- **Format**: CSV with header row
- **Required columns**:
  - `label` (or similar: `Label`, `target`, `class`, `diagnosis`)
  - Feature columns (numeric)
  - Optional: `patient_id` (will be removed)

### Example Input Structure

```csv
patient_id,nk_HRV_RMSSD,nk_HRV_MeanNN,ppg_feature1,stat_mean,...,label
p0100023,42.5,800.2,1.23,0.456,...,CAD
p0100024,38.1,785.5,1.45,0.421,...,Non-CAD
...
```

### Label Column Detection

The module automatically detects label columns with these names:
- `label`, `Label`
- `target`, `Target`
- `class`, `Class`
- `diagnosis`, `Diagnosis`

Or any column containing these terms.

**Important**: If no label column is found, the module raises a clear error:
```
DatasetPreparationError: Label column not found!
The dataset must contain a 'label' column for classification.
```

## Output Files

### 1. Cleaned Dataset
- **Path**: `output/ppg_features_cleaned.csv`
- **Contains**: Cleaned, scaled features ready for ML
- **Processing applied**:
  - All cleaning steps
  - Missing value imputation
  - Feature scaling
  - No balancing

### 2. Balanced Dataset
- **Path**: `output/ppg_features_balanced.csv`
- **Contains**: Cleaned + balanced dataset
- **Additional processing**:
  - SMOTE or undersampling
  - Equal class distribution
  - Ready for model training

## Processing Pipeline

### Step-by-Step Flow

```
1. Load Data
   ├─ Read CSV file
   ├─ Validate structure
   └─ Identify label column
   
2. Clean Features
   ├─ Drop fully null columns
   ├─ Remove alpha2 features
   ├─ Filter low variance features
   ├─ Remove correlated features (>0.95)
   └─ Drop non-feature columns
   
3. Handle Missing Values
   ├─ Drop columns with >30% missing
   └─ Impute remaining with median
   
4. Scale Features
   ├─ StandardScaler fit_transform
   └─ Preserve label column
   
5. Balance Dataset
   ├─ Check class distribution
   ├─ Apply SMOTE if needed
   └─ Fallback to undersampling
   
6. Save Outputs
   ├─ Save cleaned dataset
   └─ Save balanced dataset
```

## Configuration

### Thresholds (Customizable)

```python
class DatasetPreprocessor:
    NEAR_ZERO_VARIANCE_THRESHOLD = 1e-6     # Variance threshold
    MIN_UNIQUE_VALUES = 2                    # Minimum unique values
    CORRELATION_THRESHOLD = 0.95             # Correlation cutoff
    MISSING_THRESHOLD = 0.30                 # 30% missing threshold
    IMBALANCE_RATIO_THRESHOLD = 1.5          # Balance ratio
```

### Custom Paths

```python
preprocessor = DatasetPreprocessor(
    input_path=Path("custom/input.csv"),
    output_cleaned_path=Path("custom/cleaned.csv"),
    output_balanced_path=Path("custom/balanced.csv")
)
```

## Advanced Usage

### Individual Processing Steps

```python
from dataset_preparation import DatasetPreprocessor

preprocessor = DatasetPreprocessor()

# Step by step
df = preprocessor.load_data()
df = preprocessor.clean_features()
df = preprocessor.handle_missing(df)
df = preprocessor.scale_features(df)
df_balanced = preprocessor.balance_dataset(df)

# Save manually
preprocessor.save_outputs()
```

### Access Statistics

```python
preprocessor.run()

# View statistics
print(preprocessor.stats['original_shape'])
print(preprocessor.stats['cleaned_shape'])
print(preprocessor.stats['features_removed'])
print(preprocessor.stats['class_distribution_before'])
print(preprocessor.stats['class_distribution_after'])
```

### Custom Feature Selection

```python
# Load and do custom processing
df = preprocessor.load_data()

# Manual feature selection
features_to_keep = ['nk_HRV_RMSSD', 'nk_HRV_MeanNN', 'stat_mean']
df_custom = df[features_to_keep + ['label']]

# Continue with scaling
df_scaled = preprocessor.scale_features(df_custom)
```

## Error Handling

### Common Errors

#### 1. Missing Label Column
```python
DatasetPreparationError: Label column not found!
```
**Solution**: Add a `label` column to your dataset

#### 2. Input File Not Found
```python
DatasetPreparationError: Input file not found: output/ppg_features_final.csv
```
**Solution**: Run the feature extraction pipeline first

#### 3. Imbalanced-learn Not Installed
```
⚠ imbalanced-learn not available, skipping balancing
```
**Solution**: `pip install imbalanced-learn`

#### 4. Insufficient Features
```
⚠ Not enough features for correlation analysis
```
**Solution**: Check that dataset has >2 numeric features

## Logging

The module uses the project's logging system from `config.py`.

### Log Levels
- **INFO**: Major steps and summaries
- **DEBUG**: Detailed operations
- **WARNING**: Non-critical issues
- **ERROR**: Critical failures

### Log Output Example

```
2024-02-11 10:30:00 - dataset_preparation - INFO - STEP 1: LOADING DATA
2024-02-11 10:30:00 - dataset_preparation - INFO - ✓ Loaded dataset: (226, 135)
2024-02-11 10:30:00 - dataset_preparation - INFO - ✓ Label column identified: 'label'
2024-02-11 10:30:01 - dataset_preparation - INFO - STEP 2: FEATURE CLEANING
2024-02-11 10:30:01 - dataset_preparation - INFO - → Dropping alpha2 fractal features...
2024-02-11 10:30:01 - dataset_preparation - INFO - ✓ Dropped 5 alpha2 features
```

## Output Summary

### Console Output Example

```
====================================================================
DATASET PREPROCESSING COMPLETE
====================================================================

📊 DATASET SHAPES:
  Original:  (226, 135)
  Cleaned:   (226, 98)
  Balanced:  (300, 98)

🔧 FEATURES REMOVED:
  Total: 37
    - alpha2_features: 5
    - low_variance: 8
    - high_correlation: 18
    - non_feature: 1
    - high_missing: 5

📈 FINAL FEATURE COUNT:
  97 features

💧 MISSING VALUES:
  Imputed: 123

⚖️  CLASS DISTRIBUTION:
  Before balancing:
    CAD: 100
    Non-CAD: 126
  After balancing:
    CAD: 150
    Non-CAD: 150

📁 OUTPUT FILES:
  Cleaned:  output/ppg_features_cleaned.csv
  Balanced: output/ppg_features_balanced.csv

====================================================================
✅ Dataset ready for ML model training!
====================================================================
```

## Testing

### Run Tests

```bash
python test_dataset_preparation.py
```

### Test Coverage
- Data loading
- Label detection
- Feature cleaning
- Missing value handling
- Feature scaling
- Class balancing
- Full pipeline integration

## Integration with Pipeline

### Full Workflow

```bash
# Step 1: Extract features
python pipeline.py

# Step 2: Prepare dataset
python dataset_preparation.py

# Step 3: Train model (your code)
python train_model.py
```

### In Code

```python
from pipeline import PPGFeatureExtractionPipeline
from dataset_preparation import DatasetPreprocessor

# Extract features
pipeline = PPGFeatureExtractionPipeline(
    input_csv="data/ppg_signals.csv",
    output_csv="output/ppg_features_final.csv"
)
pipeline.run()

# Prepare for ML
preprocessor = DatasetPreprocessor()
df_cleaned, df_balanced = preprocessor.run()

# Ready for training!
X = df_balanced.drop(columns=['label'])
y = df_balanced['label']
```

## Performance

### Typical Performance
- **226 samples, 135 features**: ~2-5 seconds
- **1000 samples, 200 features**: ~10-20 seconds
- **10000 samples, 300 features**: ~1-3 minutes

### Memory Usage
- Scales linearly with dataset size
- Typical: 100-500 MB for moderate datasets

## Best Practices

### 1. Data Quality
- Ensure consistent feature extraction
- Check for data leakage
- Validate label quality

### 2. Feature Selection
- Review removed features
- Customize thresholds if needed
- Consider domain knowledge

### 3. Class Balancing
- Check if balancing improves model
- Try both SMOTE and undersampling
- Consider stratified sampling

### 4. Reproducibility
- Set random seeds
- Document preprocessing steps
- Save preprocessing parameters

## Troubleshooting

### Issue: Too Many Features Removed

**Solution**: Adjust thresholds
```python
preprocessor.CORRELATION_THRESHOLD = 0.98  # More lenient
preprocessor.NEAR_ZERO_VARIANCE_THRESHOLD = 1e-8  # Lower threshold
```

### Issue: Imbalanced Dataset Not Balanced

**Check**: IMBLEARN_AVAILABLE flag
```python
from dataset_preparation import IMBLEARN_AVAILABLE
print(f"Imbalanced-learn available: {IMBLEARN_AVAILABLE}")
```

### Issue: Out of Memory

**Solution**: Process in batches or increase RAM

### Issue: SMOTE Fails

**Fallback**: Uses RandomUnderSampler automatically
**Alternative**: Manually apply different balancing strategy

## API Reference

### Main Class

```python
class DatasetPreprocessor:
    """Main preprocessing class."""
    
    def __init__(
        self,
        input_path: Path,
        output_cleaned_path: Path,
        output_balanced_path: Path
    )
    
    def load_data() -> pd.DataFrame
    def clean_features() -> pd.DataFrame
    def handle_missing(df: pd.DataFrame) -> pd.DataFrame
    def scale_features(df: pd.DataFrame) -> pd.DataFrame
    def balance_dataset(df: pd.DataFrame) -> pd.DataFrame
    def save_outputs() -> None
    def run() -> Tuple[pd.DataFrame, pd.DataFrame]
```

### Exception Classes

```python
class DatasetPreparationError(Exception):
    """Raised when preprocessing fails."""
```

## Version History

### Version 1.0.0
- Initial release
- Complete preprocessing pipeline
- SMOTE and undersampling support
- Comprehensive logging
- Full test coverage

## License

Same as main project.

## Support

For issues or questions:
1. Check this documentation
2. Review log files in `logs/pipeline.log`
3. Run tests: `python test_dataset_preparation.py`
4. Check error messages (they're descriptive!)

## Contributing

Follow the same coding standards as the main project:
- Type hints required
- Docstrings required
- Logging required
- Tests required
- PEP 8 compliance
