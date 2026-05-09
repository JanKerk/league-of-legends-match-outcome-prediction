import os
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from scikeras.wrappers import KerasClassifier
from scipy.stats import randint, uniform, loguniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

# Enable GPU memory growth (prevents OOM)
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# Confirm GPU visibility
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Deep Neural Network using RandomSearchCV."
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default="data/adc_matches_cleaned.csv",
        help="Path to input CSV file.",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of cross-validation folds.",
    )
    parser.add_argument(
        "--n_iter",
        type=int,
        default=20,
        help="Number of random samples for RandomSearchCV.",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="models/",
        help="Directory to save the best model.",
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default="evaluation_results/",
        help="Directory for evaluation output text file.",
    )
    return parser.parse_args()
    

def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    return df


def make_splits(df: pd.DataFrame):
    df = df.copy()
    df.columns = df.columns.str.replace(r"[^a-zA-Z0-9_]", "_", regex=True)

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
    y = df["win"].astype(int)
    strat = df["stratify_col"]

    # Split 1: 80% train vs 20% temp (stratified by win+region+tier)
    X_train, X_temp, y_train, y_temp, strat_train, strat_temp = train_test_split(
        X, y, strat, test_size=0.20, random_state=SEED, stratify=strat
    )

    # Split 2: 50/50 temp → val(10% total)/test(10% total)
    X_test, X_val, y_test, y_val, strat_val, strat_test = train_test_split(
        X_temp, y_temp, strat_temp, test_size=0.50, random_state=SEED, stratify=strat_temp
    )

    return (X_train, X_val, y_train, y_val)


def build_dnn_model(meta, n_hidden=4, n_units=256, dropout=0.3, learning_rate=1e-3, l2_reg=1e-4):
    n_features = meta["n_features_in_"]

    model = tf.keras.Sequential(name="adc_postgame_dnn")
    model.add(tf.keras.layers.Input(shape=(n_features,)))

    units = int(n_units)
    # For every n_hidden add a block of layers --> Batch Normalisation -> Dense layer -> Dropout
    for layer_idx in range(int(n_hidden)):
        model.add(tf.keras.layers.BatchNormalization())
        model.add(
            tf.keras.layers.Dense(
                units,
                activation="relu",
                kernel_initializer="he_normal", # Helps preserve signal variance through the network --> good combination with ReLU
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
                name=f"dense_{layer_idx + 1}",
            )
        )
        model.add(tf.keras.layers.Dropout(dropout, name=f"dropout_{layer_idx + 1}"))
        units = max(units // 2, 32) # Reduce neurons of each layer like a pyramid design

    # Last layer for binary classification
    model.add(tf.keras.layers.Dense(1, activation="sigmoid", name="output"))

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.AUC(name="auc")],
    )
    return model


# DNN is very sensitive to feature scales --> StandardScaler
# Imputing if any values have been missed in preprocessing
def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    transformers = [("num", numeric_pipeline, numeric_features)]

    if categorical_features:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


# Custom scorer to bypass sklearn's classifier/regressor tag check
def auc_scorer(estimator, X, y):
    y_proba = estimator.predict_proba(X)
    if y_proba.ndim == 2:
        y_score = y_proba[:, -1]
    else:
        y_score = y_proba
    return roc_auc_score(y, y_score)


def run_random_search(X_train, y_train, n_iter=20, cv_splits=5):
    preprocessor = build_preprocessor(X_train)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=15,
        restore_best_weights=True,
        verbose=0,
    )

    clf = KerasClassifier(
        model=build_dnn_model,
        verbose=0,
        epochs=100,
        batch_size=512,
        validation_split=0.2,
        callbacks=[early_stopping],
        random_state=SEED,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])
    
    print(type(clf))
    print(getattr(clf, "_estimator_type", None))

    param_distributions = {
        "classifier__model__n_hidden": randint(3, 6), # radint for discrete counts
        "classifier__model__n_units": [128, 256, 512],
        "classifier__model__dropout": uniform(0.2, 0.3), # uniform for equal probability for every value
        "classifier__model__learning_rate": loguniform(1e-4, 3e-3), # loguniform for equal probability per order of magnitude
        "classifier__model__l2_reg": loguniform(1e-5, 1e-3),
        "classifier__batch_size": [256, 512, 1024],
        "classifier__epochs": [75, 100, 150],
    }

    # Define cv so it is more stable across runs
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=SEED)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=auc_scorer,
        n_jobs=1,
        cv=cv,
        refit=True,
        random_state=SEED,
        verbose=2,
    )

    search.fit(X_train, y_train)
    return search


def evaluate_model_to_file(search, X_val, y_val, eval_dir: str):
    lines = []
    lines.append("========== HYPERPARAMETER SEARCH RESULTS ==========\n")
    lines.append(f"Best params: {search.best_params_}\n")
    lines.append(f"Best CV score (ROC AUC): {search.best_score_:.6f}\n\n")

    best_model = search.best_estimator_

    y_proba = best_model.predict_proba(X_val)
    if y_proba.ndim == 2:
        y_score = y_proba[:, -1]
    else:
        y_score = y_proba
    y_pred = (y_score >= 0.5).astype(int)
    
    # Validation performance
    val_roc = float(roc_auc_score(y_val, y_score))
    val_accuracy = float(accuracy_score(y_val, y_pred))
    lines.append("---- Validation performance ----\n")
    lines.append(f"Validation ROC AUC: {val_roc:.6f}\n")
    lines.append(f"Validation Accuracy: {val_accuracy:.6f}\n")
    lines.append("Validation classification report:\n")
    lines.append(classification_report(y_val, y_pred))
    lines.append("\n")

    os.makedirs(eval_dir, exist_ok=True)
    eval_path = os.path.join(eval_dir, "dnn_evaluation.txt")
    
    # Write (append) to file
    with open(eval_path, "a", encoding="utf-8") as f:
        f.writelines(lines)

    # Also print short info to console
    print(f"Evaluation written to {eval_path}")


def plot_training_history(history, eval_dir):
    if history is None:
        print("No training history provided.")
        return

    if hasattr(history, "history"):
        history = history.history

    if not isinstance(history, dict) or len(history) == 0:
        print("History is empty or invalid.")
        return

    os.makedirs(eval_dir, exist_ok=True)
    savepath = os.path.join(eval_dir, "dnn_training_history.png")

    metric_pairs = [
        ("loss", "val_loss", "Loss"),
        ("accuracy", "val_accuracy", "Accuracy"),
        ("auc", "val_auc", "AUC"),
    ]

    available = [(m, vm, title) for m, vm, title in metric_pairs if m in history or vm in history]

    if not available:
        print(f"No plottable metrics found. Keys: {list(history.keys())}")
        return

    fig, axes = plt.subplots(1, len(available), figsize=(6 * len(available), 5))
    if len(available) == 1:
        axes = [axes]

    for ax, (train_key, val_key, title) in zip(axes, available):
        if train_key in history:
            ax.plot(history[train_key], label=f"Train {title}", linewidth=2)
        if val_key in history:
            ax.plot(history[val_key], label=f"Validation {title}", linewidth=2)

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(savepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Training history plot saved to {savepath}")

def main():
    args = parse_args()

    df = load_data(args.csv_path)
    X_train, X_val, y_train, y_val = make_splits(df)

    print(f"Training rows: {len(X_train):,}, features: {X_train.shape[1]}")
    print(f"Validation rows: {len(X_val):,}")

    search = run_random_search(X_train, y_train, n_iter=args.n_iter, cv_splits=args.cv)

    evaluate_model_to_file(search, X_val, y_val, eval_dir=args.eval_dir)

    # Save the best model
    best_model = search.best_estimator_
    best_clf = best_model.named_steps["classifier"]
    keras_model = best_clf.model_
    os.makedirs(args.model_dir, exist_ok=True)
    save_path = os.path.join(args.model_dir, "dnn_best_model.keras")
    keras_model.save(save_path)
    
    plot_training_history(best_clf.history_, eval_dir=args.eval_dir)


if __name__ == "__main__":
    main()