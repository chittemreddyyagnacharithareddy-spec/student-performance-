
from pathlib import Path
import json
import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# 1. File paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "output" / "oulad_features" / "oulad_week4_features.csv"
OUTPUT_DIR = BASE_DIR / "output" / "oulad_model_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load dataset
print("Loading OULAD dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

TARGET = "At_Risk"
GROUP = "id_student"

df = df.dropna(subset=[TARGET, GROUP]).copy()
df[TARGET] = df[TARGET].astype(int)

# 3. Prepare features
drop_columns = [
    TARGET,
    "id_student",
    "code_module",
    "code_presentation"
]

X = df.drop(columns=drop_columns, errors="ignore")
y = df[TARGET]
groups = df[GROUP]

X = X.dropna(axis=1, how="all")

numeric_columns = X.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("Numeric features:", len(numeric_columns))
print("Categorical features:", len(categorical_columns))

# 4. Split by student
print("\nSplitting dataset...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_students = set(groups.iloc[train_idx])
test_students = set(groups.iloc[test_idx])

if train_students.intersection(test_students):
    raise RuntimeError("Student overlap detected!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Student overlap check: PASSED")

# 5. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Unknown",
        keep_empty_features=True
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# 6. Models
counts = y_train.value_counts()

negative = int(counts.get(0, 0))
positive = int(counts.get(1, 0))

scale_weight = negative / positive if positive else 1.0

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        n_jobs=1,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=1,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    )
}

# 7. Train and evaluate
results = []
reports = {}

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    if hasattr(pipeline, "predict_proba"):
        scores = pipeline.predict_proba(X_test)[:, 1]
    else:
        scores = pipeline.decision_function(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, scores)

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    report = classification_report(
        y_test, predictions, zero_division=0
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))
    print("Confusion Matrix:\n", matrix)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": auc
    })

    reports[name] = {
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }

    filename = name.lower().replace(" ", "_") + ".joblib"

    joblib.dump(
        pipeline,
        OUTPUT_DIR / filename,
        compress=3
    )

    print("Saved:", filename)

    del pipeline

# 8. Save comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "F1_Score",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

# 9. Save evaluation report
with open(
    OUTPUT_DIR / "model_evaluation_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(reports, f, indent=4)

# 10. Create comparison chart
chart = results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
]

ax = chart.plot(kind="bar", figsize=(12, 6))
ax.set_title("OULAD ML Model Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_comparison.png",
    dpi=200
)

plt.close()

print("\nMODEL TRAINING COMPLETED!")
print("Results saved in:", OUTPUT_DIR)
