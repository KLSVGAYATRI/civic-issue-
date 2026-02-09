# ML Model Training Guide

This directory contains scripts for training machine learning models to classify and analyze civic issues.

## Overview

Three ML models are trained to replace the heuristic-based classifiers:

1. **Department Classifier** - Routes issues to the correct department (Medical, Road, Sanitation, Fire, Electricity)
2. **Severity Scorer** - Predicts severity/priority scores (0.0-1.0)
3. **Sensitivity Detector** - Identifies sensitive/confidential content (binary classification)

## Prerequisites

Install ML dependencies:

```bash
pip install -r requirements.txt
```

## Step 1: Download Dataset

Download NYC 311 Service Requests data:

```bash
python scripts/download_dataset.py
```

This will:
- Fetch 500,000 recent records from NYC Open Data
- Preprocess and combine text fields
- Calculate response times
- Save to `data/raw/nyc_311.csv`

**Optional:** Set `SOCRATA_APP_TOKEN` environment variable for higher API rate limits (get one at https://data.cityofnewyork.us/).

## Step 2: Preprocess Data

Create training and test datasets:

```bash
python -c "
from pathlib import Path
import pandas as pd
from app.ml.training.utils import create_training_dataset, split_train_test, save_processed_data

# Load raw data
raw_df = pd.read_csv('data/raw/nyc_311.csv')

# Create training dataset with labels
df = create_training_dataset(raw_df)

# Split into train and test sets
train_df, test_df = split_train_test(df, test_size=0.2, random_state=42)

# Save processed data
save_processed_data(train_df, test_df, 'data/processed')
"
```

This will:
- Map complaint types to our 5 departments
- Calculate severity scores from response times
- Detect sensitive content (keyword-based seed labels)
- Split into train (80%) and test (20%) sets
- Save to `data/processed/train.csv` and `data/processed/test.csv`

## Step 3: Train Models

Train each model individually:

### Department Classifier

```bash
python app/ml/training/train_department.py
```

**Output:**
- Model: `app/ml/models/department_classifier.pkl`
- Metadata: `app/ml/models/department_classifier_metadata.json`
- Target accuracy: >85%

### Severity Regressor

```bash
python app/ml/training/train_severity.py
```

**Output:**
- Model: `app/ml/models/severity_regressor.pkl`
- Metadata: `app/ml/models/severity_regressor_metadata.json`
- Target RMSE: <0.15

### Sensitivity Detector

```bash
python app/ml/training/train_sensitivity.py
```

**Output:**
- Model: `app/ml/models/sensitivity_detector.pkl`
- Metadata: `app/ml/models/sensitivity_detector_metadata.json`
- Target F1-score: >0.75

## Step 4: Test Integration

Start the Flask application:

```bash
flask --app run.py run
```

Check logs for model loading:
```
INFO: ML models loaded successfully
```

Or if models not found:
```
WARNING: ML models not loaded; using heuristic classifiers
```

## Model Performance Evaluation

After training, review the metadata files for performance metrics:

```bash
cat app/ml/models/department_classifier_metadata.json
cat app/ml/models/severity_regressor_metadata.json
cat app/ml/models/sensitivity_detector_metadata.json
```

## Troubleshooting

### Models not loading

1. Check that `.pkl` files exist in `app/ml/models/`
2. Verify file permissions
3. Check Flask logs for errors

### Poor model performance

1. Increase training data size (edit `SAMPLE_SIZE` in `download_dataset.py`)
2. Enable hyperparameter tuning (set `use_grid_search=True` in training scripts)
3. Fine-tune on your own historical data

### Class imbalance in sensitivity detection

If sensitivity detection has low recall, enable SMOTE:

```bash
python -c "from app.ml.training.train_sensitivity import main; main(use_smote=True)"
```

## Advanced: Hyperparameter Tuning

For better performance, enable grid search (slower but more accurate):

```python
# In train_department.py
main(use_grid_search=True)
```

## Retraining Schedule

Recommended retraining frequency:
- **Quarterly** - Retrain with new data to prevent model drift
- **After major events** - Retrain if issue patterns change significantly
- **When accuracy drops** - Monitor metrics and retrain if performance degrades

## Dataset Sources

### Primary: NYC 311 Service Requests
- URL: https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9
- Size: Millions of records (we use 500k)
- Update frequency: Real-time

### Alternatives:
- Chicago 311: https://data.cityofchicago.org/Service-Requests/311-Service-Requests/v6vf-nfxy
- San Francisco 311: https://data.sfgov.org/City-Infrastructure/Case-Data-from-San-Francisco-311-SF311-/vw6y-z8j6

## Model Architecture

### Department Classifier
```
Input Text → TF-IDF Vectorizer → LinearSVC → Department Label + Confidence
```

### Severity Scorer
```
Input Text → TF-IDF Vectorizer → GradientBoostingRegressor → Severity Score (0.0-1.0)
```

### Sensitivity Detector
```
Input Text → TF-IDF Vectorizer → LogisticRegression (balanced) → Sensitive/Not Sensitive + Probability
```

## Next Steps

1. Monitor model performance in production
2. Collect your own labeled data for fine-tuning
3. Set up automated retraining pipeline
4. Add A/B testing to compare ML vs heuristic performance
5. Experiment with deep learning models (transformers) for better accuracy
