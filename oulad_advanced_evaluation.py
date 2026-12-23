
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "output" / "oulad_features" / "oulad_week4_features.csv"
MODEL_DIR = BASE_DIR / "output" / "oulad_model_results"
OUTPUT_DIR = BASE_DIR / "output" / "oulad_advanced_evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

TARGET = "At_Risk"
GROUP = "id_student"

df = df.dropna(subset=[TARGET, GROUP]).copy()

X = df.drop(
    columns=[TARGET, GROUP, "code_module", "code_presentation"],
    errors="ignore"
)

y = df[TARGET].astype(int)
groups = df[GROUP]

# Load trained models
model_names = [
    "random_forest",
    "xgboost"
]

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc"
}

cv = GroupKFold(n_splits=5)

all_results = []

for name in model_names:

    print("\nEvaluating:", name)

    model_path = MODEL_DIR / f"{name}.joblib"
    model = joblib.load(model_path)

    scores = cross_validate(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    row = {"Model": name}

    for metric in scoring:
        values = scores[f"test_{metric}"]

        row[metric + "_mean"] = values.mean()
        row[metric + "_std"] = values.std()

        print(
            metric,
            "Mean:", round(values.mean(), 4),
            "Std:", round(values.std(), 4)
        )

    all_results.append(row)

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "five_fold_cv_results.csv",
    index=False
)

# Feature importance from trained Random Forest
print("\nCalculating feature importance...")

rf_pipeline = joblib.load(
    MODEL_DIR / "random_forest.joblib"
)

preprocessor = rf_pipeline.named_steps["preprocessing"]
rf_model = rf_pipeline.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()
importance = rf_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "random_forest_feature_importance.csv",
    index=False
)

top_features = importance_df.head(15).sort_values(
    "Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))
plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 15 Important Features - Random Forest")
plt.xlabel("Feature Importance")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=200
)

plt.close()

print("\nAdvanced evaluation completed!")
print("Results folder:", OUTPUT_DIR)
print("\nCross-validation results:")
print(results_df.to_string(index=False))
print("\nTop 15 important features:")
print(importance_df.head(15).to_string(index=False))
