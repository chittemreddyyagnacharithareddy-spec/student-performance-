"""
Train and evaluate ML models for Student Performance Early Warning System.
Uses leakage-safe preprocessed dataset and the existing stratified 40k/10k split.

Outputs:
- output/model_comparison.csv
- output/model_evaluation_report.xlsx
- output/models/*.joblib

Reproducible, no original-data modification, no synthetic records.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    XGBClassifier = None
    HAS_XGBOOST = False

RANDOM_STATE = 42
TARGET = "At_Risk_Flag"
PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "output"
DATA_PATH = OUTPUT / "preprocessed_student_performance.csv"
CLEANED_PATH = OUTPUT / "cleaned_student_performance.csv"  # for leakage/label-construction audit only
MODELS_DIR = OUTPUT / "models"


def build_models(num_features, cat_features):
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_scaled = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    num_tree = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    pre_scaled = ColumnTransformer([
        ("num", num_scaled, num_features),
        ("cat", cat_pipe, cat_features),
    ], remainder="drop", verbose_feature_names_out=False)
    pre_tree = ColumnTransformer([
        ("num", num_tree, num_features),
        ("cat", cat_pipe, cat_features),
    ], remainder="drop", verbose_feature_names_out=False)

    models = {}
    models["Random Forest"] = {
        "estimator": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "preprocessor": pre_tree,
        "preprocessing_note": "Median imputation + OneHotEncoder (no scaling; tree-based).",
    }
    if HAS_XGBOOST:
        models["XGBoost"] = {
            "estimator": XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9,
                colsample_bytree=0.9, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
            ),
            "preprocessor": pre_tree,
            "preprocessing_note": "Median imputation + OneHotEncoder (no scaling; tree/boosting-based).",
        }
    else:
        models["XGBoost"] = {
            "estimator": None,
            "preprocessor": pre_tree,
            "preprocessing_note": "XGBoost not installed; skipped.",
        }
    models["Decision Tree"] = {
        "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "preprocessor": pre_tree,
        "preprocessing_note": "Median imputation + OneHotEncoder (no scaling; tree-based).",
    }
    models["Logistic Regression"] = {
        "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, solver="lbfgs"),
        "preprocessor": pre_scaled,
        "preprocessing_note": "Median imputation + StandardScaler + OneHotEncoder (scaled linear model).",
    }
    # LinearSVC used as SVM for scalability on 40k rows.
    models["Support Vector Machine"] = {
        "estimator": LinearSVC(random_state=RANDOM_STATE, max_iter=5000, dual="auto"),
        "preprocessor": pre_scaled,
        "preprocessing_note": "Median imputation + StandardScaler + OneHotEncoder (LinearSVC; linear SVM chosen for 40k-row scalability).",
    }
    return models


def evaluate(y_true, y_pred):
    # Positive class is 1 (At-Risk)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


def cm_to_df(cm):
    # rows = actual, cols = predicted
    return pd.DataFrame(cm, index=["Actual_0_NotAtRisk", "Actual_1_AtRisk"],
                        columns=["Pred_0_NotAtRisk", "Pred_1_AtRisk"])


def audit_target_construction(cleaned_df: pd.DataFrame) -> dict:
    """Check how At_Risk_Flag appears to be constructed (diagnostic only; no data modification)."""
    audit = {}
    if "At_Risk_Flag" not in cleaned_df.columns:
        audit["note"] = "At_Risk_Flag not in cleaned dataset."
        return audit

    y = cleaned_df["At_Risk_Flag"]
    audit["target_distribution"] = y.value_counts(dropna=False).to_dict()
    audit["target_rate_1"] = float(y.mean())

    checks = []
    for col in ["Risk_Level", "Early_Warning_Alert", "Performance_Category", "Final_Semester_SGPA", "Final_Semester_Percentage"]:
        if col not in cleaned_df.columns:
            continue
        if pd.api.types.is_numeric_dtype(cleaned_df[col]):
            grp = cleaned_df.groupby("At_Risk_Flag")[col].agg(["min", "max", "mean", "median"]).round(4)
            checks.append({"column": col, "type": "numeric_group_stats", "stats": grp.to_dict()})
        else:
            ct = pd.crosstab(cleaned_df[col], y, normalize="index").round(4)
            deterministic = bool(((ct == 0) | (ct == 1)).all().all())
            checks.append({
                "column": col,
                "type": "categorical_crosstab_row_normalized",
                "deterministic_mapping": deterministic,
                "crosstab": ct.to_dict(),
            })
    audit["outcome_column_checks"] = checks

    if "Risk_Level" in cleaned_df.columns:
        for candidate in ["High", "Low", "Moderate"]:
            mask = cleaned_df["Risk_Level"].astype(str).str.lower() == candidate.lower()
            if mask.any():
                audit[f"rate_at_risk_when_Risk_Level=={candidate}"] = float(y[mask].mean())
    if "Early_Warning_Alert" in cleaned_df.columns:
        for val in sorted(cleaned_df["Early_Warning_Alert"].dropna().astype(str).unique()):
            mask = cleaned_df["Early_Warning_Alert"].astype(str) == val
            audit[f"rate_at_risk_when_Alert=={val}"] = float(y[mask].mean())

    # Check simple threshold rules on final outcomes (diagnostic)
    for col, thresh in [("Final_Semester_SGPA", 5.0), ("Final_Semester_Percentage", 50.0)]:
        if col in cleaned_df.columns:
            s = pd.to_numeric(cleaned_df[col], errors="coerce")
            for op in ["<", "<="]:
                pred = (s < thresh).astype(int) if op == "<" else (s <= thresh).astype(int)
                valid = s.notna()
                if valid.any():
                    audit[f"rule_match_{col}_{op}_{thresh}"] = float((pred[valid] == y[valid]).mean())

    # Check if fully determined by (Risk_Level, Early_Warning_Alert) combo
    combo_cols = [c for c in ["Risk_Level", "Early_Warning_Alert", "Performance_Category"] if c in cleaned_df.columns]
    if combo_cols:
        grp = cleaned_df.groupby(combo_cols)[TARGET].agg(["min", "max", "mean", "count"])
        deterministic_groups = bool((grp["min"] == grp["max"]).all())
        audit["deterministic_by_" + "+".join(combo_cols)] = deterministic_groups
        audit["combo_group_stats"] = grp.reset_index().to_dict(orient="records")
    return audit


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    print("=" * 80)
    print("MODEL TRAINING & EVALUATION - Student Performance Early Warning System")
    print("=" * 80)
    print(f"Dataset: {DATA_PATH}")
    print(f"Shape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")

    assert TARGET in df.columns, f"Target {TARGET} missing"
    feature_cols = [c for c in df.columns if c != TARGET]
    print(f"Target: {TARGET}")
    print(f"Number of input features: {len(feature_cols)}")

    # Leakage safety check on the dataset used for modeling
    forbidden = {"Student_ID", "Student_Name", "At_Risk_Flag", "Performance_Trend", "Subjects_Failed",
                 "Final_Semester_Percentage", "Final_Semester_SGPA", "Performance_Category",
                 "Risk_Level", "Early_Warning_Alert"}
    found_forbidden = [c for c in feature_cols if c in forbidden]
    print(f"Leakage/forbidden columns present in features: {found_forbidden}")
    assert not found_forbidden, f"Leakage columns found: {found_forbidden}"

    # Split (same as preprocessing: random_state=42, test_size=0.2, stratified)
    X = df[feature_cols].copy()
    y = df[TARGET].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nSplit (same for all models):")
    print(f"  Train: {X_train.shape} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  Test:  {X_test.shape} ({len(X_test)/len(X)*100:.1f}%)")
    print(f"  Stratified: True (random_state={RANDOM_STATE})")
    print(f"  Train target dist: {y_train.value_counts().to_dict()}")
    print(f"  Test  target dist: {y_test.value_counts().to_dict()}")

    # Feature types
    cat_features = X_train.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    num_features = [c for c in X_train.columns if c not in cat_features]
    print(f"\nNumeric features ({len(num_features)}): {num_features}")
    print(f"Categorical features ({len(cat_features)}): {cat_features}")

    models = build_models(num_features, cat_features)

    results = []
    cm_frames = {}

    for name, spec in models.items():
        print(f"\n--- {name} ---")
        est = spec["estimator"]
        if est is None:
            print("  SKIPPED (not installed)")
            results.append({
                "model": name, "status": "skipped_not_installed",
                "accuracy": np.nan, "precision": np.nan, "recall": np.nan, "f1_score": np.nan,
                "tn": np.nan, "fp": np.nan, "fn": np.nan, "tp": np.nan,
                "preprocessing": spec["preprocessing_note"],
            })
            continue

        pipe = Pipeline([
            ("preprocessor", clone(spec["preprocessor"])),
            ("model", clone(est)),
        ])
        pipe.fit(X_train, y_train)
        pred_train = pipe.predict(X_train)
        pred_test = pipe.predict(X_test)
        m_train = evaluate(y_train, pred_train)
        m_test = evaluate(y_test, pred_test)
        cm = m_test["confusion_matrix"]
        tn, fp, fn, tp = cm.ravel()

        print(f"  Preprocessing: {spec['preprocessing_note']}")
        print(f"  Train Accuracy: {m_train['accuracy']:.6f} | Precision: {m_train['precision']:.6f} | Recall: {m_train['recall']:.6f} | F1: {m_train['f1_score']:.6f}")
        print(f"  Test  Accuracy: {m_test['accuracy']:.6f} | Precision: {m_test['precision']:.6f} | Recall: {m_test['recall']:.6f} | F1: {m_test['f1_score']:.6f}")
        print(f"  Confusion Matrix (test) [rows=Actual 0/1, cols=Pred 0/1]:")
        print(f"    TN={tn}  FP={fp}")
        print(f"    FN={fn}  TP={tp}")

        results.append({
            "model": name,
            "status": "ok",
            "accuracy": m_test["accuracy"],
            "precision": m_test["precision"],
            "recall": m_test["recall"],
            "f1_score": m_test["f1_score"],
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "train_accuracy": m_train["accuracy"],
            "train_precision": m_train["precision"],
            "train_recall": m_train["recall"],
            "train_f1_score": m_train["f1_score"],
            "preprocessing": spec["preprocessing_note"],
        })
        cm_frames[name] = cm_to_df(cm)

        model_path = MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib"
        joblib.dump(pipe, model_path)
        print(f"  Saved model: {model_path}")

    results_df = pd.DataFrame(results)
    results_df_sorted = results_df.sort_values(["f1_score", "accuracy"], ascending=[False, False]).reset_index(drop=True)
    results_df_sorted.insert(0, "rank", range(1, len(results_df_sorted) + 1))

    print("\n" + "=" * 80)
    print("MODEL COMPARISON (test set, same 40k/10k split)")
    print("=" * 80)
    display_cols = ["rank", "model", "accuracy", "precision", "recall", "f1_score", "tn", "fp", "fn", "tp", "status"]
    print(results_df_sorted[display_cols].to_string(index=False))

    comp_path = OUTPUT / "model_comparison.csv"
    results_df_sorted.to_csv(comp_path, index=False)
    print(f"\nSaved: {comp_path}")

    # Leakage / suspicious accuracy audit
    print("\n" + "=" * 80)
    print("SUSPICIOUS ACCURACY / TARGET-LABEL CONSTRUCTION AUDIT")
    print("=" * 80)
    audit_notes = []
    for _, row in results_df_sorted.iterrows():
        if row["status"] != "ok":
            continue
        if row["accuracy"] >= 0.99:
            msg = (f"{row['model']}: VERY HIGH test accuracy ({row['accuracy']:.4f}). Possible causes: label leakage, "
                   f"target constructed from available features, overly easy synthetic/augmented patterns, or duplicated/near-duplicated records. Requires investigation.")
            audit_notes.append(msg)
            print(" - " + msg)
        elif row["accuracy"] >= 0.95:
            msg = f"{row['model']}: High test accuracy ({row['accuracy']:.4f}). Verify label construction and real-world generalization."
            audit_notes.append(msg)
            print(" - " + msg)

    # Audit using cleaned dataset (contains outcome columns for diagnosis ONLY - not used as model inputs)
    audit = {}
    if CLEANED_PATH.exists():
        cleaned = pd.read_csv(CLEANED_PATH)
        audit = audit_target_construction(cleaned)
        print("\nTarget distribution (cleaned data):", audit.get("target_distribution"))
        print("Target rate (At_Risk=1):", round(audit.get("target_rate_1", np.nan), 6))

        for k, v in audit.items():
            if k.startswith("rate_at_risk_when_") or k.startswith("rule_match_") or k.startswith("deterministic_by_"):
                print(f"  {k}: {v}")
        for check in audit.get("outcome_column_checks", []):
            col = check["column"]
            if check["type"] == "categorical_crosstab_row_normalized":
                print(f"  {col} deterministic mapping to At_Risk_Flag: {check['deterministic_mapping']}")
                print(f"    crosstab (row-normalized): {check['crosstab']}")
            else:
                print(f"  {col} stats by At_Risk_Flag: {check['stats']}")
        if "combo_group_stats" in audit:
            print("  Group stats by (Risk_Level, Early_Warning_Alert, Performance_Category):")
            for r in audit["combo_group_stats"]:
                print(f"    {r}")
    else:
        print("Cleaned dataset not found for audit; skipped label-construction diagnosis.")
        audit_notes.append("Cleaned dataset not found for target-construction audit.")

    caution = (
        "CAUTION: These results are from the provided dataset (which includes synthetic/augmented records as indicated by Data_Origin in the source). "
        "High/suspicious metrics do NOT prove real-world accuracy. The target label appears strongly related to outcome/risk/alert fields; "
        "if At_Risk_Flag was constructed from those outcomes, the task may be trivially learnable from correlated in-semester signals in this dataset. "
        "Validate on an independent real-world dataset with a clearly defined early-warning label and a temporal/semester holdout before any deployment claim."
    )
    print("\n" + caution)
    audit_notes.append(caution)

    # Build Excel report
    report_path = OUTPUT / "model_evaluation_report.xlsx"
    summary_df = pd.DataFrame([
        {"item": "Dataset", "value": str(DATA_PATH)},
        {"item": "Target", "value": TARGET},
        {"item": "Input features (leakage-safe)", "value": len(feature_cols)},
        {"item": "Train rows", "value": len(X_train)},
        {"item": "Test rows", "value": len(X_test)},
        {"item": "Split", "value": "Stratified 80/20, random_state=42 (same for all models)"},
        {"item": "Models evaluated", "value": ", ".join(models.keys())},
        {"item": "Leakage columns found in features", "value": str(found_forbidden)},
        {"item": "Suspiciously high accuracy detected (>=0.99)", "value": any(r["status"] == "ok" and r["accuracy"] >= 0.99 for r in results)},
        {"item": "Note", "value": "Performance on this dataset (incl. synthetic/augmented source rows) does NOT prove real-world accuracy."},
    ])

    features_df = pd.DataFrame({"feature": feature_cols, "type": ["categorical" if c in cat_features else "numeric" for c in feature_cols]})
    audit_df = pd.DataFrame([{"finding": n} for n in audit_notes])

    audit_detail_rows = []
    for k, v in audit.items():
        if k == "outcome_column_checks":
            continue
        audit_detail_rows.append({"check": k, "value": json.dumps(v) if isinstance(v, (dict, list)) else v})
    for check in audit.get("outcome_column_checks", []):
        audit_detail_rows.append({"check": f"outcome_check::{check['column']}", "value": json.dumps(check, default=str)})
    audit_detail_df = pd.DataFrame(audit_detail_rows)

    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        results_df_sorted.to_excel(writer, sheet_name="Model_Comparison", index=False)
        features_df.to_excel(writer, sheet_name="Features_Used", index=False)
        audit_df.to_excel(writer, sheet_name="Suspicion_Audit", index=False)
        audit_detail_df.to_excel(writer, sheet_name="Target_Construction_Audit", index=False)
        for name, cm_df in cm_frames.items():
            cm_df.to_excel(writer, sheet_name=f"CM_{name}"[:31])
        overfit_cols = ["model", "train_accuracy", "accuracy", "train_f1_score", "f1_score", "train_precision", "precision", "train_recall", "recall"]
        overfit_cols = [c for c in overfit_cols if c in results_df_sorted.columns]
        overfit = results_df_sorted[overfit_cols].copy().rename(
            columns={"accuracy": "test_accuracy", "f1_score": "test_f1_score", "precision": "test_precision", "recall": "test_recall"})
        overfit["accuracy_gap_train_minus_test"] = overfit["train_accuracy"] - overfit["test_accuracy"]
        overfit["f1_gap_train_minus_test"] = overfit["train_f1_score"] - overfit["test_f1_score"]
        overfit.to_excel(writer, sheet_name="Train_vs_Test", index=False)

    print(f"\nSaved: {report_path}")
    print(f"Saved models in: {MODELS_DIR}")
    for p in sorted(MODELS_DIR.glob("*.joblib")):
        print(f" - {p.name} ({p.stat().st_size} bytes)")

    print("\nDONE (evaluation complete).")
    print("IMPORTANT: Do not claim these results prove real-world accuracy, especially given synthetic/augmented data and suspiciously high scores.")


if __name__ == "__main__":
    main()
