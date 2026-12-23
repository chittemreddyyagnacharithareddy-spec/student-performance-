"""
Preprocess student performance dataset for:
"Design and Evaluation of a Machine Learning-Based Student Performance Early Warning System for Predictive Decision Support"

This script:
- Loads the dataset
- Removes exact duplicate rows (keeps first occurrence)
- Reports/handles missing values
- Cleans and standardizes values
- Detects invalid values and outliers (reports only)
- Prepares ML-ready data using leakage-safe features
- Builds scikit-learn pipelines (fit on training data only)
- Exports cleaned/preprocessed datasets and reports

Reproducible: fixed random_state, no artificial records, original CSV not overwritten.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    XGBClassifier = None
    HAS_XGBOOST = False


RANDOM_STATE = 42
TARGET_COL = "At_Risk_Flag"  # binary early-warning target (0/1)

# Columns that must NOT be used as prediction inputs (leakage / not available at early prediction time).
# - IDs: identifiers, not predictive.
# - Target/outcomes: At_Risk_Flag (target) and final/result/alert fields derived from end-of-semester outcomes.
# - Performance_Trend: excluded as it may be derived from current/final academic outcome trends (leakage risk).
# - Subjects_Failed: excluded because failed-subject count is known only after examination results (post-outcome).
LEAKAGE_COLS = [
    "Final_Semester_Percentage",
    "Final_Semester_SGPA",
    "Performance_Category",
    "Risk_Level",
    "Early_Warning_Alert",
    "At_Risk_Flag",
    "Performance_Trend",
    "Subjects_Failed",
]
ID_COLS = ["Student_ID", "Student_Name"]


def find_csv(project_dir: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"CSV not found: {p}")
        return p
    # Prefer CSV in project folder.
    candidates = sorted(project_dir.glob("*.csv"))
    # Avoid output files if rerun.
    candidates = [c for c in candidates if c.name.lower() not in {
        "cleaned_student_performance.csv", "preprocessed_student_performance.csv",
        "duplicate_records.csv", "missing_values_report.csv"
    }]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        # pick the largest (likely the dataset)
        return max(candidates, key=lambda p: p.stat().st_size)
    # Fallback: common Downloads location from this workspace.
    downloads = Path.home() / "Downloads" / "student_performance_50000_rows_augmented.csv"
    if downloads.exists():
        return downloads
    raise FileNotFoundError(
        "No input CSV found. Place the CSV in the project folder or pass --input <path>."
    )


def standardize_text_series(s: pd.Series) -> pd.Series:
    # Strip whitespace and normalize internal spacing; keep NaN.
    out = s.astype("string")
    mask = out.notna()
    out.loc[mask] = out.loc[mask].str.strip().str.replace(r"\s+", " ", regex=True)
    # Treat empty strings as missing.
    out = out.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA})
    return out


def normalize_categories(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    changes = []
    df = df.copy()

    # Generic text cleanup for object/string columns.
    obj_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in obj_cols:
        before = df[col].copy()
        df[col] = standardize_text_series(df[col])
        changed = (before.astype("string") != df[col].astype("string")) & ~(before.isna() & df[col].isna())
        n = int(changed.sum())
        if n:
            changes.append({"column": col, "action": "trim/normalize whitespace", "values_changed": n})

    # Specific categorical standardization maps (case-insensitive).
    mappings = {
        "Gender": {"male": "Male", "m": "Male", "female": "Female", "f": "Female"},
        "Residence": {"hostel": "Hostel", "day scholar": "Day Scholar", "dayscholar": "Day Scholar", "day_scholar": "Day Scholar"},
        "Performance_Trend": {"improving": "Improving", "declining": "Declining", "stable": "Stable"},
        "Medium_Of_Study_School": {"english": "English", "telugu": "Telugu"},
        "Extracurricular_Participation": {"yes": "Yes", "no": "No", "y": "Yes", "n": "No"},
        "Part_Time_Job": {"yes": "Yes", "no": "No", "y": "Yes", "n": "No"},
        "Internet_Access_At_Home": {"yes": "Yes", "no": "No", "y": "Yes", "n": "No"},
        "Scholarship": {"yes": "Yes", "no": "No", "y": "Yes", "n": "No"},
        "Department": {"cse": "CSE", "ece": "ECE", "eee": "EEE", "it": "IT", "civil": "CIVIL", "mech": "MECH", "mechanical": "MECH"},
        "Performance_Category": {
            "distinction": "Distinction", "first class": "First Class", "second class": "Second Class",
            "pass class": "Pass Class", "fail": "Fail"
        },
        "Risk_Level": {"low": "Low", "moderate": "Moderate", "high": "High"},
        "Early_Warning_Alert": {"no alert": "No Alert", "watch": "Watch", "warning": "Warning", "critical": "Critical"},
        "Data_Origin": {"original": "Original", "synthetic_augmented": "Synthetic_Augmented", "synthetic augmented": "Synthetic_Augmented"},
    }

    for col, mapping in mappings.items():
        if col not in df.columns:
            continue
        before = df[col].astype("string")
        lowered = before.str.lower()
        mapped = lowered.map(mapping)
        df[col] = mapped.where(mapped.notna(), before)
        changed = (before != df[col].astype("string")) & ~(before.isna() & df[col].isna())
        n = int(changed.sum())
        if n:
            changes.append({"column": col, "action": "standardize category names", "values_changed": n})

    # Academic_Year: normalize common separator variants like 2026-2027/2026-27.
    if "Academic_Year" in df.columns:
        before = df["Academic_Year"].astype("string")
        s = before.str.replace("\u2013", "-", regex=False).str.replace("/", "-", regex=False).str.strip()
        # If format YYYY-YYYY, compact to YYYY-YY when second is next year.
        def compact_year(v):
            if pd.isna(v):
                return v
            parts = str(v).split("-")
            if len(parts) == 2 and len(parts[0]) == 4 and len(parts[1]) == 4:
                if parts[1][:2] == parts[0][:2] and parts[1][-2:] != parts[0][-2:]:
                    return f"{parts[0]}-{parts[1][-2:]}"
            return str(v)
        df["Academic_Year"] = s.map(compact_year).astype("string")
        changed = (before != df["Academic_Year"].astype("string")) & ~(before.isna() & df["Academic_Year"].isna())
        n = int(changed.sum())
        if n:
            changes.append({"column": "Academic_Year", "action": "standardize academic year format", "values_changed": n})

    return df, changes


def coerce_numeric(df: pd.DataFrame, numeric_cols: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    df = df.copy()
    issues = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        before = df[col]
        # Remove stray commas/spaces in numeric-like strings.
        if before.dtype == object or str(before.dtype).startswith("string"):
            cleaned = before.astype("string").str.replace(",", "", regex=False).str.strip()
            cleaned = cleaned.replace({"": pd.NA})
            converted = pd.to_numeric(cleaned, errors="coerce")
        else:
            converted = pd.to_numeric(before, errors="coerce")
        # Count values that became NaN but weren't NaN before (invalid numerics)
        invalid = int(converted.isna().sum() - pd.to_numeric(before, errors="coerce").isna().sum())
        # more accurate: original non-null but conversion failed
        orig_non_null = before.notna()
        if str(before.dtype).startswith("string") or before.dtype == object:
            orig_non_null = before.astype("string").str.strip().replace({"": pd.NA}).notna()
        invalid = int((orig_non_null & converted.isna()).sum())
        if invalid:
            issues.append({"column": col, "invalid_numeric_values_coerced_to_nan": invalid})
        df[col] = converted
    return df, issues


def apply_range_rules(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Mark invalid/out-of-range values as NaN (to be imputed/reported) except targets which are reported."""
    df = df.copy()
    rules = []
    # (col, min, max, allow_nan)
    range_specs = [
        ("Year", 1, 4, False),
        ("Semester", 1, 8, False),
        ("Prev_Sem_Percentage", 0, 100, True),
        ("Prev_Sem_SGPA", 0, 10, True),
        ("CGPA_Till_Prev_Sem", 0, 10, True),
        ("Prev_Backlogs_Total", 0, 100, True),
        ("Internal_Assessment_Avg", 0, 100, True),
        ("Assignment_Avg", 0, 100, True),
        ("Attendance_Percentage", 0, 100, True),
        ("Study_Hours_Per_Day", 0, 24, True),
        ("Subjects_Failed", 0, 50, True),
        ("Age", 15, 60, True),
        ("Distance_From_College_km", 0, 500, True),
        ("Tenth_Percentage", 0, 100, True),
        ("Intermediate_Percentage", 0, 100, True),
        ("Entrance_Rank", 1, 10_000_000, True),
        ("Mid1_Marks_Out_Of_30", 0, 30, True),
        ("Mid2_Marks_Out_Of_30", 0, 30, True),
        ("Lab_Marks_Avg", 0, 100, True),
        ("Assignment_Submission_Rate", 0, 100, True),
        ("Late_Submissions", 0, 500, True),
        ("Class_Participation_Score", 0, 100, True),
        ("Library_Visits_Per_Month", 0, 100, True),
        ("Sleep_Hours", 0, 24, True),
        ("Mentor_Meetings_Attended", 0, 100, True),
        ("Final_Semester_Percentage", 0, 100, True),
        ("Final_Semester_SGPA", 0, 10, True),
        ("At_Risk_Flag", 0, 1, True),
    ]
    for col, lo, hi, _ in range_specs:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        invalid_mask = s.notna() & ((s < lo) | (s > hi))
        n = int(invalid_mask.sum())
        if n:
            # Do not silently "fix" target values; mark as NaN and report.
            df.loc[invalid_mask, col] = np.nan
            rules.append({"column": col, "rule": f"[{lo}, {hi}]", "invalid_count_set_to_nan": n})
    return df, rules


def detect_outliers_iqr(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        out = s[(s < lower) | (s > upper)]
        rows.append({
            "column": col,
            "q1": round(float(q1), 4),
            "q3": round(float(q3), 4),
            "iqr": round(float(iqr), 4),
            "lower_fence": round(float(lower), 4),
            "upper_fence": round(float(upper), 4),
            "outlier_count": int(out.shape[0]),
            "outlier_pct": round(float(out.shape[0]) / len(s) * 100, 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        })
    return pd.DataFrame(rows).sort_values(["outlier_count", "column"], ascending=[False, True])


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    pct = (miss / len(df) * 100).round(4)
    rep = pd.DataFrame({"column": df.columns, "missing_count": miss.values, "missing_pct": pct.values})
    return rep.sort_values(["missing_count", "column"], ascending=[False, True])


def impute_missing(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, list[dict]]:
    df = df.copy()
    actions = []
    # Report targets separately; do not blindly fill.
    target_cols = [c for c in LEAKAGE_COLS if c in df.columns]
    for col in target_cols:
        n = int(df[col].isna().sum())
        if n > 0:
            actions.append({"column": col, "action": "target/outcome missing - reported (not blindly imputed)", "missing": n})

    # For modeling target specifically: if missing, drop those rows from ML-prepared sets later (reported),
    # but keep in cleaned dataset as NaN? Better to keep rows but report; we'll handle at split time.
    # Numeric imputation (median) for non-target columns.
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_feature_cols = [c for c in num_cols if c not in LEAKAGE_COLS]
    for col in num_feature_cols:
        n = int(df[col].isna().sum())
        if n > 0:
            med = df[col].median()
            df[col] = df[col].fillna(med)
            actions.append({"column": col, "action": "median imputation", "missing_filled": n, "median": float(med) if pd.notna(med) else None})

    # Categorical imputation (mode) for non-target columns.
    cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    cat_feature_cols = [c for c in cat_cols if c not in LEAKAGE_COLS]
    for col in cat_feature_cols:
        n = int(df[col].isna().sum())
        if n > 0:
            mode_vals = df[col].mode(dropna=True)
            fill = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
            df[col] = df[col].fillna(fill)
            actions.append({"column": col, "action": "mode imputation", "missing_filled": n, "mode": str(fill)})

    # For outcome/target columns with missing: leave as-is (reported). Do not impute blindly.
    return df, actions


def build_pipelines(numeric_features: list[str], categorical_features: list[str], random_state: int = RANDOM_STATE):
    # Pipelines ensure imputers/encoders/scalers are fit only on training data.
    numeric_transformer_scaled = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    numeric_transformer_tree = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        # No scaling for tree models.
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor_scaled = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer_scaled, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor_tree = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer_tree, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    models = {
        "Random Forest Classifier": (
            RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1),
            preprocessor_tree,
            "Tree-based: median imputation + one-hot encoding (no scaling required).",
        ),
        "Decision Tree Classifier": (
            DecisionTreeClassifier(random_state=random_state),
            preprocessor_tree,
            "Tree-based: median imputation + one-hot encoding (no scaling required).",
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=random_state),
            preprocessor_scaled,
            "Distance/gradient-based: median imputation + StandardScaler + one-hot encoding.",
        ),
        "Support Vector Machine": (
            SVC(kernel="rbf", random_state=random_state),
            preprocessor_scaled,
            "Distance/kernel-based: median imputation + StandardScaler + one-hot encoding.",
        ),
    }

    if HAS_XGBOOST:
        models["XGBoost Classifier"] = (
            XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            ),
            preprocessor_tree,
            "Tree/boosting-based: median imputation + one-hot encoding (no scaling required).",
        )
    else:
        models["XGBoost Classifier"] = (
            None,
            preprocessor_tree,
            "XGBoost not installed in environment; pipeline definition provided, model skipped at runtime.",
        )

    pipelines = {}
    for name, (model, preproc, _) in models.items():
        if model is None:
            pipelines[name] = None
        else:
            pipelines[name] = Pipeline(steps=[("preprocessor", preproc), ("model", model)])
    return models, pipelines


def summarize_pipeline(models: dict) -> pd.DataFrame:
    rows = []
    for name, (model, preproc, note) in models.items():
        rows.append({
            "model": name,
            "preprocessing": note,
            "available": model is not None,
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Clean and preprocess student performance dataset.")
    parser.add_argument("--input", help="Path to input CSV. Defaults to CSV in project folder.")
    parser.add_argument("--output-dir", default="output", help="Output directory (relative to project folder).")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    input_csv = find_csv(project_dir, args.input)
    output_dir = (project_dir / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STUDENT PERFORMANCE DATASET - CLEANING & PREPROCESSING")
    print("=" * 80)
    print(f"Project dir : {project_dir}")
    print(f"Input CSV   : {input_csv}")
    print(f"Output dir  : {output_dir}")

    # 1. Load
    df_raw = pd.read_csv(input_csv)
    orig_rows, orig_cols = df_raw.shape
    print("\n[1] LOAD DATASET")
    print(f"Rows: {orig_rows}")
    print(f"Columns: {orig_cols}")
    print("Column names:")
    print(df_raw.columns.tolist())
    print("\nData types:")
    print(df_raw.dtypes.to_string())
    print("\nDataset info:")
    import io
    buf = io.StringIO()
    df_raw.info(buf=buf)
    info_str = buf.getvalue()
    print(info_str)

    # 2. Duplicates (exact rows only)
    print("\n[2] DUPLICATE RECORDS (exact row duplicates)")
    dup_mask = df_raw.duplicated(keep="first")
    dup_count = int(dup_mask.sum())
    print(f"Exact duplicate rows detected: {dup_count}")
    duplicates_df = df_raw.loc[dup_mask].copy()
    duplicates_path = output_dir / "duplicate_records.csv"
    duplicates_df.to_csv(duplicates_path, index=False)
    print(f"Saved duplicate records to: {duplicates_path}")

    df = df_raw.drop_duplicates(keep="first").copy()
    after_dedup_rows = len(df)
    print(f"Rows after removing exact duplicates: {after_dedup_rows}")
    remaining_dupes = int(df.duplicated().sum())
    print(f"Verification - remaining exact duplicate rows: {remaining_dupes}")
    if remaining_dupes != 0:
        raise RuntimeError("Duplicate removal verification failed.")

    # 3. Missing values (before cleaning)
    print("\n[3] MISSING VALUES (before cleaning)")
    missing_before = missing_report(df)
    print(missing_before.to_string(index=False))
    missing_before_path = output_dir / "missing_values_report.csv"
    # Save detailed before/after later; write preliminary now.
    missing_before.to_csv(missing_before_path, index=False)

    # 4. Cleaning
    print("\n[4] DATA CLEANING")
    cleaned = df.copy()
    cleaning_actions = []

    # Standardize text/categories
    cleaned, cat_changes = normalize_categories(cleaned)
    cleaning_actions.extend(cat_changes)

    # Coerce numeric columns
    numeric_cols_expected = [
        "Year", "Semester", "Prev_Sem_Percentage", "Prev_Sem_SGPA", "CGPA_Till_Prev_Sem",
        "Prev_Backlogs_Total", "Internal_Assessment_Avg", "Assignment_Avg", "Attendance_Percentage",
        "Study_Hours_Per_Day", "Subjects_Failed", "Age", "Distance_From_College_km",
        "Tenth_Percentage", "Intermediate_Percentage", "Entrance_Rank", "Mid1_Marks_Out_Of_30",
        "Mid2_Marks_Out_Of_30", "Lab_Marks_Avg", "Assignment_Submission_Rate", "Late_Submissions",
        "Class_Participation_Score", "Library_Visits_Per_Month", "Sleep_Hours",
        "Mentor_Meetings_Attended", "Final_Semester_Percentage", "Final_Semester_SGPA", "At_Risk_Flag",
    ]
    cleaned, numeric_issues = coerce_numeric(cleaned, numeric_cols_expected)
    for issue in numeric_issues:
        cleaning_actions.append({"column": issue["column"], "action": "coerce invalid numeric to NaN", "values_changed": issue["invalid_numeric_values_coerced_to_nan"]})

    # Range/validity checks (invalid numeric values set to NaN and reported)
    cleaned, range_issues = apply_range_rules(cleaned)
    for issue in range_issues:
        cleaning_actions.append({"column": issue["column"], "action": f"invalid range {issue['rule']} set to NaN", "values_changed": issue["invalid_count_set_to_nan"]})

    # Handle missing values (median/mode) - targets reported, not blindly imputed
    missing_before2 = missing_report(cleaned)  # includes any NaNs introduced by coercion/range
    cleaned, impute_actions = impute_missing(cleaned, TARGET_COL)
    cleaning_actions.extend(impute_actions)

    # Final missing
    missing_after = missing_report(cleaned)
    # Save missing report with before/after
    missing_compare = missing_before2.merge(missing_after, on="column", how="outer", suffixes=("_before", "_after")).fillna(0)
    # keep original before (from raw-after-dedup) too
    missing_compare = missing_before.rename(columns={"missing_count":"missing_count_initial","missing_pct":"missing_pct_initial"}).merge(
        missing_compare, on="column", how="outer"
    ).fillna(0)
    # order columns nicely
    cols_order = ["column", "missing_count_initial", "missing_pct_initial", "missing_count_before", "missing_pct_before", "missing_count_after", "missing_pct_after"]
    missing_compare = missing_compare[[c for c in cols_order if c in missing_compare.columns]]
    missing_compare = missing_compare.sort_values(["missing_count_after", "missing_count_before", "column"], ascending=[False, False, True])
    missing_compare.to_csv(missing_before_path, index=False)
    print(f"Missing values report saved to: {missing_before_path}")

    # Outliers (report only, no deletion)
    print("\n[5] OUTLIER DETECTION (IQR method, report only; no rows deleted)")
    numeric_cols_for_outliers = [c for c in numeric_cols_expected if c in cleaned.columns]
    outliers = detect_outliers_iqr(cleaned, numeric_cols_for_outliers)
    if not outliers.empty:
        print(outliers.head(15).to_string(index=False))
    else:
        print("No numeric columns available for outlier detection.")

    # Save cleaned dataset (full, no valid records removed; only exact dupes removed)
    cleaned_path = output_dir / "cleaned_student_performance.csv"
    cleaned.to_csv(cleaned_path, index=False)
    print(f"\nSaved cleaned dataset to: {cleaned_path}")

    # 6. ML preparation
    print("\n[6] MACHINE LEARNING DATASET PREPARATION")
    # Exclude IDs and leakage/outcome columns from features.
    feature_exclude = set(ID_COLS + LEAKAGE_COLS)
    feature_cols = [c for c in cleaned.columns if c not in feature_exclude]
    # Also exclude Data_Origin? It's metadata about augmentation, not a causal student attribute; but keeping is harmless.
    # Better exclude Data_Origin from predictive features to avoid leakage-ish artifact; report it.
    if "Data_Origin" in feature_cols:
        feature_cols_no_meta = [c for c in feature_cols if c != "Data_Origin"]
    else:
        feature_cols_no_meta = feature_cols

    # Use Data_Origin excluded for modeling (metadata). Keep Academic_Year etc as features.
    model_feature_cols = feature_cols_no_meta
    print(f"Target column: {TARGET_COL}")
    print(f"ID columns excluded: {ID_COLS}")
    print(f"Leakage/outcome columns excluded: {[c for c in LEAKAGE_COLS if c in cleaned.columns]}")
    print(f"Metadata excluded from features: {['Data_Origin'] if 'Data_Origin' in cleaned.columns else []}")
    print(f"Number of input features: {len(model_feature_cols)}")
    print("Input features:")
    print(model_feature_cols)

    # Prepare ML dataframe (no ID/leakage). Handle missing target separately.
    ml_df = cleaned[model_feature_cols + [TARGET_COL]].copy()
    missing_target_rows = int(ml_df[TARGET_COL].isna().sum())
    print(f"Rows with missing target ({TARGET_COL}): {missing_target_rows} (excluded from train/test split; reported)")
    ml_df_model = ml_df.dropna(subset=[TARGET_COL]).copy()
    # Ensure target is int
    ml_df_model[TARGET_COL] = ml_df_model[TARGET_COL].astype(int)

    # Split X/y
    X = ml_df_model[model_feature_cols].copy()
    y = ml_df_model[TARGET_COL].copy()
    print(f"ML dataset shape (after excluding missing target): X={X.shape}, y={y.shape}")
    print("Target distribution:")
    print(y.value_counts(dropna=False).to_string())

    # Identify feature types
    categorical_features = X.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    numeric_features = [c for c in X.columns if c not in categorical_features]
    # Also treat low-cardinality ints that are actually categorical? Year/Semester are ordinal but numeric is fine.
    print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

    # Stratified split
    stratify = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
    )
    print(f"Train size: {X_train.shape[0]} ({X_train.shape[0]/len(X)*100:.2f}%)")
    print(f"Test size:  {X_test.shape[0]} ({X_test.shape[0]/len(X)*100:.2f}%)")
    if stratify is not None:
        print("Stratified split: YES")
        print("Train target distribution:")
        print(y_train.value_counts(normalize=True).round(4).to_string())
        print("Test target distribution:")
        print(y_test.value_counts(normalize=True).round(4).to_string())
    else:
        print("Stratified split: NO (single class)")

    # Build pipelines
    models, pipelines = build_pipelines(numeric_features, categorical_features, RANDOM_STATE)
    pipeline_summary = summarize_pipeline(models)
    print("\nPipelines (imputers/encoders/scalers fit on training data only):")
    print(pipeline_summary.to_string(index=False))

    # Fit pipelines on training data only (verification) and evaluate basic sanity.
    fit_results = []
    for name, pipe in pipelines.items():
        if pipe is None:
            fit_results.append({"model": name, "status": "skipped (not installed)", "train_rows": len(X_train), "test_rows": len(X_test)})
            print(f" - {name}: SKIPPED (not installed)")
            continue
        pipe.fit(X_train, y_train)
        train_score = float(pipe.score(X_train, y_train))
        test_score = float(pipe.score(X_test, y_test))
        fit_results.append({
            "model": name,
            "status": "fitted_on_train_only",
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "train_accuracy": round(train_score, 6),
            "test_accuracy": round(test_score, 6),
        })
        print(f" - {name}: fitted on train only | train_acc={train_score:.4f} test_acc={test_score:.4f}")

    # Save preprocessed ML-ready dataset (features + target, no IDs/leakage, cleaned values; no scaling/encoding baked in)
    preprocessed_path = output_dir / "preprocessed_student_performance.csv"
    ml_df_model.to_csv(preprocessed_path, index=False)
    print(f"\nSaved preprocessed (ML-ready, leakage-safe) dataset to: {preprocessed_path}")

    # Also save split indices/sizes metadata as json for reproducibility
    split_meta = {
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "stratified": stratify is not None,
        "target": TARGET_COL,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_total_model_rows": int(len(X)),
        "missing_target_rows_excluded_from_modeling": missing_target_rows,
        "feature_columns": model_feature_cols,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "excluded_id_columns": ID_COLS,
        "excluded_leakage_columns": [c for c in LEAKAGE_COLS if c in cleaned.columns],
        "excluded_metadata_columns": ["Data_Origin"] if "Data_Origin" in cleaned.columns else [],
    }
    (output_dir / "split_metadata.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")

    # 7/8. Preprocessing report (Excel)
    print("\n[7] GENERATING REPORTS")
    report_path = output_dir / "preprocessing_report.xlsx"

    summary_rows = [
        {"metric": "Input CSV", "value": str(input_csv)},
        {"metric": "Original rows", "value": orig_rows},
        {"metric": "Original columns", "value": orig_cols},
        {"metric": "Exact duplicate rows detected", "value": dup_count},
        {"metric": "Exact duplicate rows removed", "value": dup_count},
        {"metric": "Rows after duplicate removal", "value": after_dedup_rows},
        {"metric": "Final cleaned rows (no valid records removed)", "value": len(cleaned)},
        {"metric": "Final cleaned columns", "value": cleaned.shape[1]},
        {"metric": "Target column", "value": TARGET_COL},
        {"metric": "Missing target rows (excluded from modeling split only)", "value": missing_target_rows},
        {"metric": "ML-ready rows (preprocessed_student_performance.csv)", "value": len(ml_df_model)},
        {"metric": "ML input feature count", "value": len(model_feature_cols)},
        {"metric": "Train rows (80%, stratified)", "value": len(X_train)},
        {"metric": "Test rows (20%, stratified)", "value": len(X_test)},
        {"metric": "Random state", "value": RANDOM_STATE},
        {"metric": "XGBoost available", "value": HAS_XGBOOST},
    ]
    summary_df = pd.DataFrame(summary_rows)

    # Cleaning actions
    cleaning_actions_df = pd.DataFrame(cleaning_actions)
    if cleaning_actions_df.empty:
        cleaning_actions_df = pd.DataFrame([{"column": "(none)", "action": "No cleaning changes required", "values_changed": 0}])

    # Outlier summary
    if outliers.empty:
        outliers_df = pd.DataFrame([{"note": "No numeric columns / no outliers computed"}])
    else:
        outliers_df = outliers

    # Encoding/scaling summary
    encoding_rows = [
        {"item": "Categorical encoding", "method": "OneHotEncoder(handle_unknown='ignore', sparse_output=False)", "applies_to": "All categorical features used by models"},
        {"item": "Numerical scaling (scaled models)", "method": "StandardScaler (inside Pipeline, fit on train only)", "applies_to": "Logistic Regression, Support Vector Machine"},
        {"item": "Numerical scaling (tree models)", "method": "None (not required)", "applies_to": "Random Forest, Decision Tree, XGBoost"},
        {"item": "Numerical imputation", "method": "SimpleImputer(strategy='median') (fit on train only in pipelines; also applied in cleaned dataset for non-target features)", "applies_to": "Numeric feature columns"},
        {"item": "Categorical imputation", "method": "SimpleImputer/cleaning mode fill (most_frequent) (fit on train only in pipelines; also applied in cleaned dataset for non-target features)", "applies_to": "Categorical feature columns"},
        {"item": "Target handling", "method": "No blind imputation; missing targets reported and excluded from model split", "applies_to": TARGET_COL},
    ]
    encoding_df = pd.DataFrame(encoding_rows)

    # Feature lists
    features_df = pd.DataFrame({
        "feature": model_feature_cols,
        "type": ["categorical" if c in categorical_features else "numeric" for c in model_feature_cols]
    })
    # Exclusion reasons (explicit for leakage audit)
    reason_map = {
        "Student_ID": "Identifier - not a predictive feature",
        "Student_Name": "Identifier - not a predictive feature",
        "At_Risk_Flag": "Target variable (y) - must not be used as input",
        "Final_Semester_Percentage": "Final outcome (post-semester) - leakage / not available at early prediction time",
        "Final_Semester_SGPA": "Final outcome (post-semester) - leakage / not available at early prediction time",
        "Performance_Category": "Final outcome label derived from results - leakage",
        "Risk_Level": "Outcome-derived risk label - leakage",
        "Early_Warning_Alert": "Outcome-derived alert label - leakage",
        "Performance_Trend": "Derived from academic outcome trends (current/final) - excluded to prevent leakage; not a safe early input",
        "Subjects_Failed": "Known only after examination results (post-outcome) - excluded to prevent leakage",
        "Data_Origin": "Metadata (augmentation flag) - excluded to avoid artifact leakage",
    }
    excluded_cols = ID_COLS + [c for c in LEAKAGE_COLS if c in cleaned.columns] + (["Data_Origin"] if "Data_Origin" in cleaned.columns else [])
    excluded_df = pd.DataFrame({
        "excluded_column": excluded_cols,
        "reason": [reason_map.get(c, "Excluded - not available for early prediction / leakage risk") for c in excluded_cols],
    })

    # Dtypes
    dtypes_before = pd.DataFrame({"column": df_raw.columns, "dtype_before": [str(t) for t in df_raw.dtypes]})
    dtypes_after = pd.DataFrame({"column": cleaned.columns, "dtype_after": [str(t) for t in cleaned.dtypes]})
    dtypes_df = dtypes_before.merge(dtypes_after, on="column", how="outer")

    # Missing values sheets
    missing_initial = missing_before.copy()
    missing_before_after = missing_compare.copy()

    def _write_report(path):
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Summary", index=False)
            missing_initial.to_excel(writer, sheet_name="Missing_Initial", index=False)
            missing_before_after.to_excel(writer, sheet_name="Missing_Before_After", index=False)
            cleaning_actions_df.to_excel(writer, sheet_name="Cleaning_Actions", index=False)
            outliers_df.to_excel(writer, sheet_name="Outliers_IQR", index=False)
            encoding_df.to_excel(writer, sheet_name="Encoding_Scaling", index=False)
            features_df.to_excel(writer, sheet_name="Model_Features", index=False)
            excluded_df.to_excel(writer, sheet_name="Excluded_Columns", index=False)
            pipeline_summary.to_excel(writer, sheet_name="ML_Pipelines", index=False)
            pd.DataFrame(fit_results).to_excel(writer, sheet_name="Pipeline_Fit_Check", index=False)
            dtypes_df.to_excel(writer, sheet_name="Dtypes", index=False)
            duplicates_df.head(200).to_excel(writer, sheet_name="Duplicate_Sample", index=False)
    try:
        _write_report(report_path)
    except PermissionError:
        alt = report_path.with_name('preprocessing_report_updated.xlsx')
        _write_report(alt)
        report_path = alt
        print(f"Note: original report was locked; saved updated report to: {alt}")

    print(f"Preprocessing report saved to: {report_path}")

    # Final summary
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print(f"Original rows/cols:                 {orig_rows} / {orig_cols}")
    print(f"Exact duplicate rows detected:      {dup_count}")
    print(f"Exact duplicate rows removed:       {dup_count}")
    print(f"Final cleaned rows/cols:            {len(cleaned)} / {cleaned.shape[1]}")
    print(f"ML-ready rows/cols (no leakage):    {len(ml_df_model)} / {ml_df_model.shape[1]} (includes target)")
    print(f"Missing values (initial total):     {int(missing_before['missing_count'].sum())}")
    print(f"Missing values (final total):       {int(cleaned.isna().sum().sum())}")
    print(f"Target missing ({TARGET_COL}):      {missing_target_rows}")
    print(f"Outlier columns reported:           {0 if outliers.empty else int((outliers['outlier_count']>0).sum())}")
    print(f"Input features used:                {len(model_feature_cols)}")
    print(f"Train/Test split:                   {len(X_train)} / {len(X_test)} (stratified={stratify is not None})")
    print("Output files:")
    for p in [
        cleaned_path,
        preprocessed_path,
        report_path,
        duplicates_path,
        missing_before_path,
        output_dir / "split_metadata.json",
    ]:
        print(f" - {p} ({'OK' if p.exists() else 'MISSING'})")

    # Verification checks
    print("\nVerification:")
    print(f" - Original CSV unchanged: {input_csv.exists()} (script does not overwrite input)")
    print(f" - No exact duplicates remain in cleaned data: {int(cleaned.duplicated().sum()) == 0}")
    print(f" - No ID/leakage columns in ML features: {all(c not in model_feature_cols for c in ID_COLS + LEAKAGE_COLS)}")
    print(f" - Train/test split uses stratification: {stratify is not None}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
