# Master thesis

# TOC
- [Data Collection](#data-collection)
    - [What the script does](#data-collection-what)
    - [Run the script](#data-collection-run)
    - [Options](#data-collection-options)
    - [Merge data](#data-collection-merge-data)
- [EDA and further Data Cleaning](#eda-and-further-data-cleaning)
    - [What the notebook does](#eda_cleaning-what)
- [Data Preprocessing](#data-preprocessing)
    - [What the script does](#data-preprocessing-what)
    - [Run the script](#data-preprocessing-run)
- [Model Training](#model-training)
    - [Traditional Machine Learning models](#ml-training)
        - [Run the script](#ml-training-run)
        - [Options](#ml-training-options)
    - [Deep Neural Network](#dnn-training)
        - [Run the script](#dnn-training-run)
        - [Options](#dnn-training-options)
- [Model Test and Feature Importance Analysis](#model-test-and-feature-importance-analysis)
    - [What the notebook does](#test_feature_importance-what)

# Data Collection
<span id="data-collection-what"></span>
## What the script does

Collects balanced League of Legends ranked match data (solo/duo queue 420) from Riot API v4/v5. Samples PUUIDs uniformly across regions/tiers/divisions (Iron-Diamond) or high-elo (Master+). Outputs CSVs per region/tier/division for analysis/ML. Robust rate limiting/retries.

<span id="data-collection-run"></span>
## Run the script

### Requirements
```shell
pip install pandas requests python-dotenv
```
**Riot API key** in `.env`:
```shell
API_KEY=your_key
```
Add `.env` to `.gitignore`.

### Quick Start
Make script executable if required:
```shell
chmod +x data_collection.py
```
**Run**:
```shell
python data_collection.py
```

<span id="data-collection-options"></span>
## Options

| Option | Description | Default |
|--------|-------------|---------|
| `--mode` | Data scope: `low` (Iron-Diamond), `high` (Master+), `all` (both) | `all` |
| `--regions` | Regions (space-separated, e.g. `--regions euw1 kr na1`) | All 15 regions |
| `--tiers` | Tiers (`low` mode; space-separated, e.g. `--tiers GOLD PLATINUM`) | `IRON BRONZE SILVER GOLD PLATINUM EMERALD DIAMOND` |
| `--divisions` | Divisions (`low` mode; space-separated, e.g. `--divisions I II`) | `I II III IV` |
| `--elos` | High-elo queues (`high` mode; space-separated) | `masterleagues grandmasterleagues challengerleagues` |
| `--matches-per-combo` | Matches per region-tier-div (`low`) or region-elo (`high`) combo | `200` |
| `--max-puuids-per-combo` | Max PUUIDs sampled per combo | `20` |

### Example
```shell
python data_collection.py --mode low --regions euw1 --tiers PLATINUM --divisions I II --matches-per-combo 50 --max-puuids-per-combo 10
```

<span id="data-collection-merge-data"></span>
## Merge data

In order to merge the output of  `data_collection.py`, `merge_data.py` merges CSV files from the `data/` directory into a single normalised Pandas CSV (`data/all_matches.csv`). It parses filenames to add region, tier, and division columns automatically.

Make script executable if required:
```shell
chmod +x preprocessing.py
```
**Run**:
```shell
python merge_data.py
```

# Data Preprocessing
<span id="data-preprocessing-what"></span>
## What the script does

Preprocesses merged League of Legends match data from `data/all_matches.csv` by flattening nested JSON in `info.participants`, exploding per player, and filtering to BOTTOM lane (ADC) players only. Selects 120 key stats (kills, damage, vision, gold, challenges, objectives, pings) plus metadata (`win`, `info.gameDuration`, `region`, `tier`, `division`). Outputs chunked, memory-efficient `data/adc_matches`.csv for ML analysis.

<span id="data-preprocessing-run"></span>
## Run the script

### Requirements
```shell
pip install pandas
```

### Quick Start
Make script executable if required:
```shell
chmod +x preprocessing.py
```
**Run**:
```shell
python preprocessing.py
```

# EDA and further Data Cleaning
<span id="eda_cleaning-what"></span>
## What the notebook does

`eda_and_cleaning.ipynb` performs comprehensive Exploratory Data Analysis (EDA) and data cleaning on the League of Legends ADC dataset loaded from `data/adc_matches.csv` (output of `preprocessing.py`), transforming it to `data/adc_matches_cleaned.csv` ready for ML training. It covers initial inspection, duplicate/null/outlier detection and handling, feature engineering (binary conversion, imputation), correlation analysis (dropping high-correlated low-signal features), visualisations (distributions, heatmaps, region-tier balances), and stratified train/val/test split verification.

# Model Training
<span id="ml-training"></span>
## Traditional Machine Learning models

`ml_training.py` trains a binary classification model on the cleaned League of Legends dataset from `data/adc_matches_cleaned.csv` using one of three options: Random Forest, XGBoost, or LightGBM. It sanitizes feature names, creates a stratified train/validation split based on `win + region + tier`, runs hyperparameter search (GridSearchCV for Random Forest, RandomSearchCV for XGBoost and LightGBM), evaluates the best model on the validation set, and saves the trained estimator to disk.

<span id="ml-training-run"></span>
### Run the script

#### Requirements
```shell
pip install pandas scikit-learn joblib
```
For XGBoost or LightGBM, also install:
```shell
pip install xgboost lightgbm
```

#### Quick Start
Make script executable if required:
```shell
chmod +x ml_training.py
```
**Run one of the supported models**:
```shell
python ml_training.py --model rf
python ml_training.py --model xgb
python ml_training.py --model lgbm
```

<span id="ml-training-options"></span>
### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--csv_path` | Path to input CSV file | `data/adc_matches_cleaned.csv` |
| `--model` | Model to train: `rf`, `xgb`, or `lgbm` | required |
| `--n_jobs` | Parallel jobs for search | `-1` |
| `--cv` | Cross-validation folds | `5` |
| `--eval_dir` | Directory for evaluation output text file | `evaluation_results/` |
| `--model_dir` | Directory to save the best model | `models/` |
| `--n_iter` | Random search iterations for XGB/LGBM | `500` |

### Example
```shell
python ml_training.py --model xgb --csv_path data/adc_matches_cleaned.csv --eval_dir results/ --model_dir models/ --n_iter 2000
```
The script appends ROC AUC and classification report output to the evaluation file and saves the best model as a `.pkl` file.

<span id="dnn-training"></span>
## Deep Neural Network model

`dnn_training.py` trains a configurable Deep Neural Network (using Keras/TensorFlow) for binary classification on the cleaned League of Legends ADC dataset from `data/adc_matches_cleaned.csv`. Features a pyramid architecture with BatchNorm + Dense + Dropout blocks, automatic preprocessing (scaling, imputation, one-hot), GPU support, and RandomizedSearchCV hyperparameter optimization. Includes early stopping, stratified splits, ROC AUC scoring, and saves model + training plots.

<span id="dnn-training-run"></span>
### Run the script

#### Requirements
```shell
pip install pandas scikit-learn scikeras tensorflow matplotlib scipy
```
GPU recommended (script auto-configures memory growth).

#### Quick Start
Make script executable if required:
```shell
chmod +x dnn_training.py
```
**Run**:
```shell
python dnn_training.py
```

<span id="dnn-training-options"></span>
### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--csv_path` | Path to input CSV file | `data/adc_matches_cleaned.csv` |
| `--cv` | Cross-validation folds | `5` |
| `--n_iter` | Random search iterations | `20` |
| `--model_dir` | Directory to save the best model | `models/` |
| `--eval_dir` | Directory for evaluation output text file and plot | `evaluation_results/` |

### Example
```shell
python dnn_training.py --csv_path data/adc_matches_cleaned.csv --n_iter 50 --cv 3 --model_dir models/dnn/
```
The script appends ROC AUC, accuracy, classification report to `dnn_evaluation.txt` and saves the model as `.keras` and training curves plot.

# Model Test and Feature Importance Analysis
<span id="test_feature_importance-what"></span>
## What the notebook does

`test_feature-importance.ipynb` loads trained ML models (RF, XGBoost, LightGBM) and DNN from the `models/` directory, recreates the stratified train/val/test splits from `data/adc_matches_cleaned.csv`, evaluates test performance (accuracy, ROC AUC, classification reports), and extracts/computes feature importances using both native methods (for tree models) and permutation importance (all models, including DNN via wrapper). Analyses subgroup stability by region/tier and generates visualisations: top-15 features per model, top-5 features of a model by region/tier.