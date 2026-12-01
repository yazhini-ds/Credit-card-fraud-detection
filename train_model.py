"""
Credit Card Fraud Detection - model training
--------------------------------------------
Dataset : Kaggle "Credit Card Fraud Detection" (ULB) -> save as data/creditcard.csv
Run     : python train_model.py

What it does
1. Loads and checks the data (duplicates, missing values, class imbalance)
2. Scales Time and Amount (fit on the training set only, to avoid data leakage)
3. Trains a Random Forest (main model) and Logistic Regression (baseline)
4. Evaluates with precision, recall, F1, ROC-AUC and PR-AUC (NOT accuracy)
5. Saves the model, metrics, plots and two demo transactions for the web app
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/creditcard.csv")
MODEL_DIR = Path("model")
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
SCALE_COLS = ["Time", "Amount"]
THRESHOLD = 0.5  # probability above which a transaction is flagged as fraud
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise SystemExit(
            "Dataset not found. Download creditcard.csv from Kaggle and put it "
            "in the data/ folder (see README.md)."
        )
    df = pd.read_csv(DATA_PATH)
    missing = set(FEATURES + ["Class"]) - set(df.columns)
    if missing:
        raise SystemExit(f"CSV is missing expected columns: {sorted(missing)}")

    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df):,} duplicate rows")
    print(f"Missing values: {int(df.isna().sum().sum())}")

    counts = df["Class"].value_counts()
    fraud_pct = counts.get(1, 0) / len(df) * 100
    print(f"Legit: {counts.get(0, 0):,} | Fraud: {counts.get(1, 0):,} ({fraud_pct:.3f}%)")
    return df


def plot_class_balance(df: pd.DataFrame) -> None:
    counts = df["Class"].value_counts().sort_index()
    plt.figure(figsize=(5, 4))
    plt.bar(["Legit (0)", "Fraud (1)"], counts.values, color=["#2f855a", "#c53030"])
    plt.yscale("log")
    plt.title("Class distribution (log scale)")
    plt.ylabel("Transactions")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "class_balance.png", dpi=150)
    plt.close()


def evaluate(name, model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    metrics = {
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
    }
    print(f"\n===== {name} =====")
    print(classification_report(y_test, pred, target_names=["Legit", "Fraud"], digits=4, zero_division=0))
    print(f"ROC-AUC: {metrics['roc_auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f}")
    return proba, pred, {k: round(float(v), 4) for k, v in metrics.items()}


def pick_demo_samples(X_test_raw, y_test, proba) -> dict:
    """One correctly-classified legit and one fraud transaction for the web demo."""
    proba_s = pd.Series(proba, index=X_test_raw.index)
    fraud_hits = proba_s[(y_test == 1) & (proba_s >= THRESHOLD)]
    legit_ok = proba_s[(y_test == 0) & (proba_s < THRESHOLD)]
    fraud_idx = (fraud_hits if len(fraud_hits) else proba_s[y_test == 1]).sample(
        1, random_state=RANDOM_STATE
    ).index[0]
    legit_idx = legit_ok.sample(1, random_state=RANDOM_STATE).index[0]
    return {
        "legit": [round(float(v), 6) for v in X_test_raw.loc[legit_idx, FEATURES]],
        "fraud": [round(float(v), 6) for v in X_test_raw.loc[fraud_idx, FEATURES]],
    }


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    df = load_data()
    plot_class_balance(df)

    X, y = df[FEATURES], df["Class"]
    # stratify keeps the same tiny fraud percentage in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Scale Time and Amount using statistics from the TRAINING data only
    scaler = StandardScaler().fit(X_train[SCALE_COLS])
    X_train_s, X_test_s = X_train.copy(), X_test.copy()
    X_train_s[SCALE_COLS] = scaler.transform(X_train[SCALE_COLS])
    X_test_s[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])

    # class_weight handles the imbalance by penalising missed frauds more
    print("\nTraining Logistic Regression baseline ...")
    baseline = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    ).fit(X_train_s, y_train)

    print("Training Random Forest (this can take a few minutes) ...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ).fit(X_train_s, y_train)

    lr_proba, _, lr_metrics = evaluate("Logistic Regression (baseline)", baseline, X_test_s, y_test)
    rf_proba, rf_pred, rf_metrics = evaluate("Random Forest (main model)", rf, X_test_s, y_test)

    # ---- plots ----
    ConfusionMatrixDisplay.from_predictions(
        y_test, rf_pred, display_labels=["Legit", "Fraud"], cmap="Blues", values_format="d"
    )
    plt.title("Random Forest - confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, rf_proba, name="Random Forest", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_test, lr_proba, name="Logistic Regression", ax=ax)
    ax.set_title("Precision-Recall curve")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "pr_curve.png", dpi=150)
    plt.close()

    importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values().tail(15)
    plt.figure(figsize=(6, 5))
    importances.plot(kind="barh", color="#12355b")
    plt.title("Top 15 feature importances (Random Forest)")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "feature_importance.png", dpi=150)
    plt.close()

    # ---- save everything the web app needs ----
    tn, fp, fn, tp = (int(v) for v in pd.crosstab(y_test, rf_pred).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0).values.ravel())
    results = {
        "dataset_rows": int(len(df)),
        "fraud_rows": int(y.sum()),
        "test_rows": int(len(y_test)),
        "threshold": THRESHOLD,
        "random_forest": rf_metrics,
        "logistic_regression_baseline": lr_metrics,
        "rf_confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    (MODEL_DIR / "samples.json").write_text(
        json.dumps(pick_demo_samples(X_test, y_test, rf_proba))
    )
    joblib.dump(
        {"model": rf, "scaler": scaler, "features": FEATURES, "threshold": THRESHOLD},
        MODEL_DIR / "fraud_model.joblib",
        compress=3,
    )
    print(f"\nSaved model, metrics and plots to {MODEL_DIR}/")
    print(json.dumps(results["rf_confusion_matrix"]))


if __name__ == "__main__":
    main()
