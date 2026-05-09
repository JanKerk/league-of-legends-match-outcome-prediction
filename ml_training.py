#!/usr/bin/env python3
import argparse
import os

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

# Only install and import if used
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    import lightgbm as lgb
except ImportError:
    lgb = None

SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train RF/XGBoost/LightGBM with stratified splits and Grid/RandomSearchCV."
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default="data/adc_matches_cleaned.csv",
        help="Path to input CSV file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["rf", "xgb", "lgbm"],
        help="Which model to run grid search for: rf, xgb, or lgbm.",
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=-1,
        help="Number of parallel jobs for Grid/RandomSearchCV.",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of cross-validation folds.",
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default="evaluation_results/",
        help="Directory for evaluation output text file.",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="models/",
        help="Directory to save the best model.",
    )
    parser.add_argument(
        "--n_iter",
        type=int,
        default=500,
        help="Number of random samples for RandomSearchCV.",
    )
    return parser.parse_args()


def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    return df


def make_splits(df: pd.DataFrame):
    # Sanitize column names to not run into LightGBM errors --> even if the feature names do not have any JSON like characters
    df.columns = df.columns.str.replace(r'[^a-zA-Z0-9_]', '_', regex=True)
    
    # Temp stratify col: win_region_tier
    df["stratify_col"] = (
        df["win"].astype(str)
        + "_"
        + df["region"].astype(str)
        + "_"
        + df["tier"].astype(str)
    )
    
    # Columns to exclude from training and validation
    exclude_cols = ["win", "region", "tier", "division", "stratify_col"]

    # Features and target
    feature_cols = df.columns.difference(exclude_cols).tolist()
    X = df[feature_cols].copy()
    y = df["win"]
    strat = df["stratify_col"]

    # Split 1: 80% train vs 20% temp (stratified by win+region+tier)
    X_train, X_temp, y_train, y_temp, strat_train, strat_temp = train_test_split(
        X, y, strat, test_size=0.20, random_state=SEED, stratify=strat)

    # Split 2: 50/50 temp → val(10% total)/test(10% total)
    X_test, X_val, y_test, y_val, strat_val, strat_test = train_test_split(
        X_temp, y_temp, strat_temp, test_size=0.50, random_state=SEED, stratify=strat_temp
    )

    return (X_train, X_val, y_train, y_val)


def get_model_and_params(model_name: str):
    if model_name == "rf":
        model = RandomForestClassifier(
            random_state=SEED,
            n_jobs=-1,
            min_samples_split=2,
            criterion="gini", # default
            bootstrap=True # default
        )
        param_grid = {
            "n_estimators": [200, 500, 1000],
            "max_depth": [None, 10, 20],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"],
            "class_weight": [None, "balanced"]
        }   
    elif model_name == "xgb":
        model = XGBClassifier(
            random_state=SEED,
            tree_method="hist",
            objective="binary:logistic",
            booster="gbtree",
            scale_pos_weight=1, # default
            gamma=0, # default
        )
        param_grid = {
            "n_estimators": [200, 500, 1000],
            "max_depth": [3, 6, 10],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.7, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.9, 1.0],
            "min_child_weight": [1, 3, 5],
            "reg_alpha": [0, 0.1, 1.0],
            "reg_lambda": [1, 2.0],
        }
    elif model_name == "lgbm":
        model = lgb.LGBMClassifier(
            random_state=SEED,
            n_jobs=1, # So there is no thread oversubscription when using RandomSearchCV
            objective="binary",
            boosting_type="gbdt",
            verbose=-1,
            scale_pos_weight=1, # default
            min_child_weight=1e-3, # default
            bagging_fraction=1.0, # default
            feature_fraction=1.0, # default
            force_col_wise=True # Force to use column_wise data
        )
        param_grid = {
            "n_estimators": [200, 500, 1000],
            "num_leaves": [31, 63, 127],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [-1, 6, 12],
            "colsample_bytree": [0.7, 0.9, 1.0],
            "min_child_samples": [20, 50, 100],
            "reg_alpha": [0, 0.1, 1.0],
            "reg_lambda": [0.1, 1, 10]
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model, param_grid

def run_search(model, param_grid, X_train, y_train, model_name, cv=5, n_jobs=-1, n_iter=500):
    non_numeric = X_train.select_dtypes(exclude=["number"]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric columns in X_train: {non_numeric}")
    
    if model_name == "rf":
        print("Running GridSearch...")
        gs = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv, n_jobs=n_jobs, verbose=2
        )
    else:
        print("Running RandomSearch...")
        gs = RandomizedSearchCV(    # XGB/LGBM too large for GridSearch
            estimator=model,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv, n_jobs=n_jobs,
            random_state=SEED, verbose=2
        )
    gs.fit(X_train, y_train)
    return gs

def save_model(model, model_name: str, model_dir: str):
    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, f"{model_name}_best_model.pkl")
    joblib.dump(model, save_path)
    print(f"Model saved to {save_path}")

def evaluate_model_to_file(gs, X_val, y_val, eval_dir: str, model_name: str):
    lines = []
    lines.append("========== HYPERPARAMETER SEARCH RESULTS ==========\n")
    lines.append(f"Best params: {gs.best_params_}\n")
    lines.append(f"Best CV score (ROC AUC): {gs.best_score_:.6f}\n\n")

    best_model = gs.best_estimator_

    # Validation performance
    val_proba = best_model.predict_proba(X_val)[:, 1]
    val_pred = best_model.predict(X_val)
    val_roc = roc_auc_score(y_val, val_proba)
    lines.append("---- Validation performance ----\n")
    lines.append(f"Validation ROC AUC: {val_roc:.6f}\n")
    lines.append("Validation classification report:\n")
    lines.append(classification_report(y_val, val_pred))
    lines.append("\n")

    os.makedirs(eval_dir, exist_ok=True)
    eval_path = os.path.join(eval_dir, f"{model_name}_evaluation.txt")
    
    # Write (append) to file
    with open(eval_path, "a", encoding="utf-8") as f:
        f.writelines(lines)

    # Also print short info to console
    print(f"Evaluation written to {eval_path}")


def main():
    args = parse_args()

    print("Loading data...")
    df = load_data(args.csv_path)
    print("Making data splits...")
    X_train, X_val, y_train, y_val = make_splits(df)
    
    print(f"Training rows: {len(X_train):,}, features: {X_train.shape[1]}")
    print(f"Validation rows: {len(X_val):,}")

    model, param_grid = get_model_and_params(args.model)
    gs = run_search(model=model, param_grid=param_grid, X_train=X_train, y_train=y_train, cv=args.cv, n_jobs=args.n_jobs, model_name=args.model, n_iter=args.n_iter)

    print("Evaluating...")
    evaluate_model_to_file(gs, X_val, y_val, args.eval_dir, args.model)
    save_model(gs.best_estimator_, args.model, args.model_dir)
    print("Model saved!")


if __name__ == "__main__":
    main()