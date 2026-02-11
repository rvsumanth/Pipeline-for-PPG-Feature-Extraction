# Quick Start: Dataset Preparation Module

## Installation

```bash
# Install all dependencies
pip install -r requirements.txt

# Or install just what's needed for dataset prep
pip install pandas numpy scikit-learn imbalanced-learn
```

## Usage

### Option 1: Command Line (Recommended)

```bash
# Run dataset preparation
python dataset_preparation.py
```

### Option 2: Python API

```python
from dataset_preparation import DatasetPreprocessor

# Initialize and run
preprocessor = DatasetPreprocessor()
df_cleaned, df_balanced = preprocessor.run()

# Use the datasets
print(f"Cleaned: {df_cleaned.shape}")
print(f"Balanced: {df_balanced.shape}")
```

### Option 3: Makefile

```bash
# Just prepare dataset
make prepare

# Run full pipeline (extraction + preparation)
make pipeline
```

## Input Requirements

Your dataset **MUST** have:
1. A label column (named: `label`, `Label`, `target`, `class`, or `diagnosis`)
2. Numeric feature columns
3. Located at: `output/ppg_features_final.csv`

Example:
```csv
patient_id,nk_HRV_RMSSD,stat_mean,ppg_feature1,...,label
p0100023,42.5,0.456,1.23,...,CAD
p0100024,38.1,0.421,1.45,...,Non-CAD
```

## What It Does

### 1. Cleaning (Automatic)
✓ Removes fully null columns  
✓ Drops alpha2 fractal features  
✓ Filters low-variance features  
✓ Removes correlated features (>0.95)  
✓ Drops patient_id column  

### 2. Missing Values (Automatic)
✓ Drops columns with >30% missing  
✓ Imputes rest with median  

### 3. Scaling (Automatic)
✓ StandardScaler (zero mean, unit variance)  
✓ Label preserved (not scaled)  

### 4. Balancing (Automatic)
✓ Detects class imbalance  
✓ Applies SMOTE if ratio > 1.5  
✓ Falls back to undersampling if SMOTE fails  

## Output Files

After running, you get:

1. **`output/ppg_features_cleaned.csv`**
   - Cleaned and scaled features
   - Ready for feature selection
   - Original class distribution

2. **`output/ppg_features_balanced.csv`**
   - Everything from cleaned
   - Plus class balancing
   - **Use this for model training**

## Example Output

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

✅ Dataset ready for ML model training!
====================================================================
```

## Next Steps

After preparation, use the balanced dataset:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load balanced dataset
df = pd.read_csv('output/ppg_features_balanced.csv')

# Split features and labels
X = df.drop(columns=['label'])
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluate
score = model.score(X_test, y_test)
print(f"Accuracy: {score:.2%}")
```

## Troubleshooting

### Error: Label column not found
**Problem**: No label column in your dataset  
**Solution**: Add a column named `label` with your class labels

### Error: Input file not found
**Problem**: Feature extraction hasn't run yet  
**Solution**: Run `python pipeline.py` first

### Warning: imbalanced-learn not available
**Problem**: Package not installed  
**Solution**: `pip install imbalanced-learn`

### Too many features removed
**Problem**: Thresholds too strict  
**Solution**: Adjust in code:
```python
preprocessor = DatasetPreprocessor()
preprocessor.CORRELATION_THRESHOLD = 0.98  # More lenient
preprocessor.run()
```

## Configuration

Default thresholds (can be customized):

```python
NEAR_ZERO_VARIANCE_THRESHOLD = 1e-6      # Variance threshold
MIN_UNIQUE_VALUES = 2                     # Min unique values
CORRELATION_THRESHOLD = 0.95              # Correlation cutoff
MISSING_THRESHOLD = 0.30                  # 30% missing
IMBALANCE_RATIO_THRESHOLD = 1.5           # Balance ratio
```

## Full Workflow

```bash
# 1. Extract features from PPG signals
python pipeline.py

# 2. Prepare dataset for ML
python dataset_preparation.py

# 3. Train your model
python your_model_training_script.py
```

Or use Makefile:
```bash
make pipeline  # Does steps 1 & 2
```

## Testing

```bash
# Test the module
python test_dataset_preparation.py

# Should output:
# test_drop_alpha2_features ... ok
# test_full_pipeline ... ok
# test_handle_missing ... ok
# test_load_data ... ok
# ...
# OK
```

## Documentation

- **Full docs**: See `DATASET_PREPARATION.md`
- **Main project**: See `README.md`
- **Code**: Fully documented with docstrings

## Features Checklist

✅ OOP structure with `DatasetPreprocessor` class  
✅ Uses `get_logger()` from `config.py`  
✅ Type hints throughout  
✅ Comprehensive docstrings  
✅ Error handling and validation  
✅ Detailed logging  
✅ Configurable paths  
✅ Statistics tracking  
✅ Test suite included  

## Support

If you encounter issues:
1. Check `logs/pipeline.log`
2. Read error messages (they're descriptive!)
3. Review `DATASET_PREPARATION.md`
4. Run tests to verify installation

---

**That's it!** You now have a production-grade dataset preparation module integrated with your PPG pipeline. 🚀
