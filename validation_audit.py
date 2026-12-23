"""
Advanced validation audit for Student Performance Early Warning System.

- Does NOT modify original dataset or existing trained models.
- Does NOT generate synthetic records.
- Saves new results to output/validation_audit/

Audits:
- data origin / augmentation structure
- overlap/leakage across random split
- group-based split (by Student_ID as reliable identifier; also origin-aware evaluation)
- cross-validation (leakage-safe pipelines)
- feature-target encoding checks
- target rule-construction investigation
- re-evaluation of 5 models
- comparison with existing random-split results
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
from sklearn.model_selection import StratifiedKFold, GroupKFold, train_test_split, cross_validate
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
OUT = PROJECT / "output"
AUDIT = OUT / "validation_audit"
AUDIT.mkdir(parents=True, exist_ok=True)
MODELS_DIR = AUDIT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CLEANED = OUT / "cleaned_student_performance.csv"
PREPROCESSED = OUT / "preprocessed_student_performance.csv"
EXISTING_COMPARISON = OUT / "model_comparison.csv"


def build_models(num_features, cat_features):
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_scaled = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    num_tree = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    pre_scaled = ColumnTransformer([("num", num_scaled, num_features), ("cat", cat_pipe, cat_features)], remainder="drop")
    pre_tree = ColumnTransformer([("num", num_tree, num_features), ("cat", cat_pipe, cat_features)], remainder="drop")

    models = {
        "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1), pre_tree,
                          "Median imputation + OneHotEncoder (no scaling; tree-based)."),
        "XGBoost": (XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9,
                                  colsample_bytree=0.9, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1) if HAS_XGBOOST else None,
                    pre_tree, "Median imputation + OneHotEncoder (no scaling; boosting)." if HAS_XGBOOST else "XGBoost not installed."),
        "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE), pre_tree,
                          "Median imputation + OneHotEncoder (no scaling; tree-based)."),
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, solver="lbfgs"), pre_scaled,
                                "Median imputation + StandardScaler + OneHotEncoder (linear)."),
        "Support Vector Machine": (LinearSVC(random_state=RANDOM_STATE, max_iter=5000, dual="auto"), pre_scaled,
                                   "Median imputation + StandardScaler + OneHotEncoder (LinearSVC for scalability)."),
    }
    return models


def metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def eval_models(models, X_train, y_train, X_test, y_test, context):
    rows = []
    for name, (est, pre, note) in models.items():
        if est is None:
            rows.append({"context": context, "model": name, "status": "skipped", "preprocessing": note})
            continue
        pipe = Pipeline([("preprocessor", clone(pre)), ("model", clone(est))])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        m = metrics(y_test, pred)
        rows.append({"context": context, "model": name, "status": "ok", **m, "n_train": len(X_train), "n_test": len(X_test), "preprocessing": note})
        # save only group-split full-data models? no, save audit models with context prefix
        safe = f"{context}__{name}".lower().replace(" ", "_").replace("/", "_")
        joblib.dump(pipe, MODELS_DIR / f"{safe}.joblib")
        print(f"  {name}: acc={m['accuracy']:.4f} prec={m['precision']:.4f} rec={m['recall']:.4f} f1={m['f1_score']:.4f} cm=TN{m['tn']}/FP{m['fp']}/FN{m['fn']}/TP{m['tp']}")
    return rows


def main():
    warnings.filterwarnings("ignore")
    cleaned = pd.read_csv(CLEANED)
    pre = pd.read_csv(PREPROCESSED)
    print("Loaded cleaned:", cleaned.shape, " preprocessed:", pre.shape)

    # ---------- 1. Data origin / creation audit ----------
    origin_summary = cleaned["Data_Origin"].value_counts(dropna=False).rename_axis("Data_Origin").reset_index(name="count")
    origin_summary["pct"] = (origin_summary["count"] / len(cleaned) * 100).round(4)
    origin_target = cleaned.groupby("Data_Origin")[TARGET].agg(["count", "sum", "mean"]).reset_index()
    origin_target.columns = ["Data_Origin", "rows", "at_risk_count", "at_risk_rate"]
    print("\n=== 1. DATA ORIGIN / AUGMENTATION AUDIT ===")
    print(origin_summary.to_string(index=False))
    print(origin_target.to_string(index=False))

    # identity/uniqueness checks
    id_unique = cleaned["Student_ID"].nunique()
    name_unique = cleaned["Student_Name"].nunique()
    rows_per_id = cleaned["Student_ID"].value_counts().value_counts().to_dict()
    ids_multi_origin = int((cleaned.groupby("Student_ID")["Data_Origin"].nunique() > 1).sum())
    dup_name_dept_year_sem_year = int(cleaned.duplicated(["Student_Name","Department","Year","Semester","Academic_Year"]).sum())
    # feature fingerprint excluding IDs/name/origin
    exclude = ["Student_ID","Student_Name","Data_Origin"]
    feat_all = [c for c in cleaned.columns if c not in exclude]
    feat_fp = cleaned[feat_all].astype(str).agg("||".join, axis=1)
    shared_fp = len(set(feat_fp[cleaned["Data_Origin"]=="Original"]) & set(feat_fp[cleaned["Data_Origin"]=="Synthetic_Augmented"]))
    exact_feat_dups = int(cleaned.duplicated(feat_all).sum())

    creation_audit = pd.DataFrame([
        {"check": "Total rows", "value": len(cleaned)},
        {"check": "Original rows (Data_Origin=Original)", "value": int((cleaned["Data_Origin"]=="Original").sum())},
        {"check": "Augmented rows (Data_Origin=Synthetic_Augmented)", "value": int((cleaned["Data_Origin"]=="Synthetic_Augmented").sum())},
        {"check": "Unique Student_ID values", "value": id_unique},
        {"check": "Rows per Student_ID distribution", "value": json.dumps(rows_per_id)},
        {"check": "Student_IDs appearing in multiple origins", "value": ids_multi_origin},
        {"check": "Unique Student_Name values", "value": name_unique},
        {"check": "Duplicate Name+Dept+Year+Semester+Academic_Year combos", "value": dup_name_dept_year_sem_year},
        {"check": "Exact feature-row duplicates (excluding ID/Name/Origin)", "value": exact_feat_dups},
        {"check": "Shared feature fingerprints between Original and Augmented", "value": shared_fp},
        {"check": "Academic year values", "value": json.dumps(cleaned["Academic_Year"].value_counts().to_dict())},
        {"check": "Conclusion", "value": "Dataset contains 1,000 Original + 49,000 Synthetic_Augmented rows. Each row has a unique Student_ID and no exact feature fingerprint overlap between Original and Augmented; this suggests augmentation generated distinct synthetic records (not row copies) but they may follow learned/template distributions. No reliable original-student group key links augmented rows back to a specific original student record."},
    ])
    creation_audit.to_csv(AUDIT / "data_origin_audit.csv", index=False)
    print(creation_audit.to_string(index=False))

    # ---------- 2. Overlap audit for existing random split ----------
    print("\n=== 2. RANDOM SPLIT OVERLAP / CONTAMINATION AUDIT ===")
    feature_cols = [c for c in pre.columns if c != TARGET]
    X = pre[feature_cols].copy()
    y = pre[TARGET].astype(int).copy()
    # Recreate existing random split exactly
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, pre.index, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    # Map indices back to cleaned rows (same row order preserved through pipeline)
    cleaned_train = cleaned.loc[idx_train]
    cleaned_test = cleaned.loc[idx_test]
    train_ids = set(cleaned_train["Student_ID"])
    test_ids = set(cleaned_test["Student_ID"])
    overlap_ids = train_ids & test_ids
    # also name overlap
    train_names = set(cleaned_train["Student_Name"])
    test_names = set(cleaned_test["Student_Name"])
    overlap_names = train_names & test_names

    random_overlap = pd.DataFrame([
        {"check": "Random split train rows", "value": len(idx_train)},
        {"check": "Random split test rows", "value": len(idx_test)},
        {"check": "Train Original rows", "value": int((cleaned_train["Data_Origin"]=="Original").sum())},
        {"check": "Train Augmented rows", "value": int((cleaned_train["Data_Origin"]=="Synthetic_Augmented").sum())},
        {"check": "Test Original rows", "value": int((cleaned_test["Data_Origin"]=="Original").sum())},
        {"check": "Test Augmented rows", "value": int((cleaned_test["Data_Origin"]=="Synthetic_Augmented").sum())},
        {"check": "Overlapping Student_IDs between train/test", "value": len(overlap_ids)},
        {"check": "Overlapping Student_Names between train/test", "value": len(overlap_names)},
        {"check": "Same-origin-only? (both contain Original and Augmented)", "value": True},
        {"check": "Interpretation", "value": "No Student_ID overlap (IDs are unique per row). However, train and test both contain a mix of Original and Synthetic_Augmented records. Because augmented records were generated from the original distribution/seed patterns, random row-level splitting can overestimate performance (augmentation leakage / distribution memorization), even without exact row duplicates."},
    ])
    random_overlap.to_csv(AUDIT / "random_split_overlap_audit.csv", index=False)
    print(random_overlap.to_string(index=False))

    # ---------- 3/4/7. Validation strategies ----------
    print("\n=== 3-4-7. MODEL RE-EVALUATION (LEAKAGE-SAFE PIPELINES) ===")
    cat_features = X.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    num_features = [c for c in X.columns if c not in cat_features]
    models = build_models(num_features, cat_features)

    all_results = []

    # A) Existing random split (reproduced)
    print("\n-- A) Random stratified split (reproduced, same as before) --")
    all_results += eval_models(models, X_train, y_train, X_test, y_test, "random_stratified_80_20")

    # B) Group-based split by Student_ID (reliable unique id) - equivalent to row split but demonstrates group mechanism;
    # also do GroupShuffleSplit-like manual split by groups to be explicit.
    # Since each Student_ID is unique (1 row), GroupShuffleSplit on Student_ID is equivalent to random split by group.
    # We'll use GroupShuffleSplit.
    from sklearn.model_selection import GroupShuffleSplit
    groups = cleaned["Student_ID"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    g_train_idx, g_test_idx = next(gss.split(X, y, groups=groups))
    Xg_train, Xg_test = X.iloc[g_train_idx], X.iloc[g_test_idx]
    yg_train, yg_test = y.iloc[g_train_idx], y.iloc[g_test_idx]
    print("\n-- B) Group-based split by Student_ID (GroupShuffleSplit, prevents same-ID leakage) --")
    print(f"  Train={len(g_train_idx)} Test={len(g_test_idx)} overlap IDs={len(set(cleaned.iloc[g_train_idx].Student_ID) & set(cleaned.iloc[g_test_idx].Student_ID))}")
    all_results += eval_models(models, Xg_train, yg_train, Xg_test, yg_test, "group_split_student_id")

    # C) Origin-aware split: train on Synthetic_Augmented, test on Original (real-only test) - important audit
    train_mask = cleaned["Data_Origin"] == "Synthetic_Augmented"
    test_mask = cleaned["Data_Origin"] == "Original"
    Xo_train, Xo_test = X.loc[train_mask], X.loc[test_mask]
    yo_train, yo_test = y.loc[train_mask], y.loc[test_mask]
    print("\n-- C) Origin-aware split: Train=Synthetic_Augmented (49000), Test=Original (1000) --")
    print(f"  Train dist: {yo_train.value_counts().to_dict()} Test dist: {yo_test.value_counts().to_dict()}")
    all_results += eval_models(models, Xo_train, yo_train, Xo_test, yo_test, "train_augmented_test_original")

    # D) Reverse: train on Original only, test on Augmented (small real training) - stress test
    print("\n-- D) Origin-aware split: Train=Original (1000), Test=Synthetic_Augmented (49000) --")
    all_results += eval_models(models, Xo_test, yo_test, Xo_train, yo_train, "train_original_test_augmented")

    # E) Original-only stratified split (real records only; small but most meaningful)
    orig_mask = cleaned["Data_Origin"] == "Original"
    X_orig = X.loc[orig_mask]
    y_orig = y.loc[orig_mask]
    Xor_train, Xor_test, yor_train, yor_test = train_test_split(X_orig, y_orig, test_size=0.2, random_state=RANDOM_STATE, stratify=y_orig)
    print(f"\n-- E) Original-only stratified split (n={len(X_orig)}; train={len(Xor_train)} test={len(Xor_test)}) --")
    all_results += eval_models(models, Xor_train, yor_train, Xor_test, yor_test, "original_only_stratified_80_20")

    # ---------- 4. Cross-validation ----------
    print("\n=== 4. CROSS-VALIDATION (leakage-safe pipelines) ===")
    cv_rows = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy":"accuracy","precision":"precision","recall":"recall","f1":"f1"}

    def run_cv(Xcv, ycv, cv, context, groups=None):
        rows = []
        for name, (est, pre, note) in models.items():
            if est is None:
                continue
            pipe = Pipeline([("preprocessor", clone(pre)), ("model", clone(est))])
            cv_res = cross_validate(pipe, Xcv, ycv, cv=cv, scoring=scoring, groups=groups, n_jobs=-1, return_train_score=False)
            rows.append({
                "context": context, "model": name, "cv_folds": cv.get_n_splits() if hasattr(cv,'get_n_splits') else 5,
                "accuracy_mean": cv_res["test_accuracy"].mean(), "accuracy_std": cv_res["test_accuracy"].std(),
                "precision_mean": cv_res["test_precision"].mean(), "precision_std": cv_res["test_precision"].std(),
                "recall_mean": cv_res["test_recall"].mean(), "recall_std": cv_res["test_recall"].std(),
                "f1_mean": cv_res["test_f1"].mean(), "f1_std": cv_res["test_f1"].std(),
                "n_samples": len(ycv)
            })
            print(f"  {context} | {name}: acc={cv_res['test_accuracy'].mean():.4f}±{cv_res['test_accuracy'].std():.4f} f1={cv_res['test_f1'].mean():.4f}±{cv_res['test_f1'].std():.4f}")
        return rows

    print("\n-- CV-A: 5-fold stratified CV on full preprocessed dataset (row-level) --")
    cv_rows += run_cv(X, y, skf, "cv_5fold_full_row_level")

    print("\n-- CV-B: 5-fold stratified CV on ORIGINAL records only (n=1000) --")
    cv_rows += run_cv(X_orig, y_orig, StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE), "cv_5fold_original_only")

    # Group CV by Student_ID is trivial since unique; but include for completeness
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    print("\n-- CV-C: 5-fold GroupKFold by Student_ID (unique IDs; equivalent to row split) --")
    cv_rows += run_cv(X, y, gkf, "cv_5fold_group_student_id", groups=cleaned["Student_ID"])

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(AUDIT / "cross_validation_results.csv", index=False)

    # ---------- 5. Feature -> target encoding audit ----------
    print("\n=== 5. FEATURE-TARGET ENCODING / PROXY AUDIT ===")
    enc_rows = []
    for col in feature_cols:
        s = pre[col]
        if pd.api.types.is_numeric_dtype(s):
            # correlation and separation
            corr = float(pd.to_numeric(s, errors='coerce').corr(y))
            grp = pre.groupby(TARGET)[col].agg(['mean','median','min','max'])
            # best single-threshold accuracy
            vals = pd.to_numeric(s, errors='coerce')
            best_acc = 0; best_rule = ''
            if vals.notna().sum() > 0:
                thresholds = np.quantile(vals.dropna(), np.linspace(0.01,0.99,50))
                for t in thresholds:
                    for pred in [(vals < t).astype(int), (vals <= t).astype(int), (vals > t).astype(int), (vals >= t).astype(int)]:
                        acc = float((pred[vals.notna()] == y[vals.notna()]).mean())
                        if acc > best_acc:
                            best_acc = acc
                # record rule roughly
                for t in thresholds:
                    for namep, pred in [('<', (vals < t).astype(int)), ('>=', (vals >= t).astype(int))]:
                        acc = float((pred[vals.notna()] == y[vals.notna()]).mean())
                        if acc == best_acc:
                            best_rule = f"{col} {namep} {t:.4f}"; break
                    if best_rule: break
            enc_rows.append({"feature": col, "type": "numeric", "corr_with_target": round(corr,4),
                             "best_single_threshold_accuracy": round(best_acc,4), "best_rule_hint": best_rule,
                             "mean_class_0": round(float(grp.loc[0,'mean']),4) if 0 in grp.index else None,
                             "mean_class_1": round(float(grp.loc[1,'mean']),4) if 1 in grp.index else None})
        else:
            ct = pd.crosstab(pre[col], y, normalize='index')
            # max row purity
            purity = float(ct.max(axis=1).mean()) if not ct.empty else None
            # if any category maps perfectly
            deterministic = bool(((ct==0)|(ct==1)).all().all()) if not ct.empty else False
            enc_rows.append({"feature": col, "type": "categorical", "corr_with_target": None,
                             "best_single_threshold_accuracy": None, "best_rule_hint": f"deterministic={deterministic}",
                             "mean_class_0": None, "mean_class_1": None, "category_purity_mean": round(purity,4) if purity else None})
    enc_df = pd.DataFrame(enc_rows).sort_values(["best_single_threshold_accuracy","corr_with_target"], ascending=False)
    enc_df.to_csv(AUDIT / "feature_target_encoding_audit.csv", index=False)
    print(enc_df.head(15).to_string(index=False))

    # ---------- 6. Target rule-construction investigation ----------
    print("\n=== 6. TARGET RULE-CONSTRUCTION INVESTIGATION ===")
    rule_rows = []
    # check outcome columns against target (diagnostic - these are NOT model inputs)
    for col in ["Risk_Level","Early_Warning_Alert","Performance_Category","Final_Semester_SGPA","Final_Semester_Percentage","Final_Semester_Percentage","Subjects_Failed","Performance_Trend"]:
        if col not in cleaned.columns: continue
        if pd.api.types.is_numeric_dtype(cleaned[col]):
            for thresh in [4.0,4.5,5.0,5.5,6.0,40,45,50,55,60]:
                s = pd.to_numeric(cleaned[col], errors='coerce')
                for op_name, pred in [(" < ", (s < thresh).astype(int)), (" <= ", (s <= thresh).astype(int))]:
                    valid=s.notna()
                    acc=float((pred[valid]==cleaned.loc[valid,TARGET]).mean())
                    if acc>0.85:
                        rule_rows.append({"source_column":col,"rule":f"{col}{op_name}{thresh} => At_Risk=1","match_accuracy":round(acc,6),"note":"diagnostic only (outcome column)"})
        else:
            ct = pd.crosstab(cleaned[col], cleaned[TARGET], normalize='index')
            deterministic = bool(((ct==0)|(ct==1)).all().all())
            rule_rows.append({"source_column":col,"rule":"category -> At_Risk mapping","match_accuracy":1.0 if deterministic else None,
                              "note":f"deterministic={deterministic}; mapping={ct.round(4).to_dict()}"})
    # also check combo
    combo_cols = ["Risk_Level","Early_Warning_Alert","Performance_Category"]
    grp = cleaned.groupby(combo_cols)[TARGET].agg(['min','max','mean','count']).reset_index()
    deterministic_combo = bool((grp['min']==grp['max']).all())
    rule_rows.append({"source_column":"+".join(combo_cols),"rule":"combo determines At_Risk_Flag","match_accuracy":1.0 if deterministic_combo else None,
                      "note":f"deterministic={deterministic_combo}; groups={len(grp)}"})
    rule_df = pd.DataFrame(rule_rows)
    rule_df.to_csv(AUDIT / "target_rule_investigation.csv", index=False)
    print(rule_df.to_string(index=False))

    # ---------- 9. Comparison with existing random-split results ----------
    print("\n=== 9. COMPARISON: EXISTING RANDOM SPLIT VS NEW VALIDATION ===")
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(AUDIT / "all_validation_results.csv", index=False)

    if EXISTING_COMPARISON.exists():
        old = pd.read_csv(EXISTING_COMPARISON)
        old["context"] = "existing_random_split_report"
        # normalize cols
        keep = ["context","model","accuracy","precision","recall","f1_score","tn","fp","fn","tp"]
        old2 = old[[c for c in keep if c in old.columns]].copy()
        new2 = results_df[[c for c in keep if c in results_df.columns]].copy()
        comp = pd.concat([old2, new2], ignore_index=True)
    else:
        comp = results_df
    comp.to_csv(AUDIT / "comparison_existing_vs_new_validation.csv", index=False)

    # Pivot summary for key contexts
    pivot = results_df[results_df["status"]=="ok"].pivot_table(index="model", columns="context", values=["accuracy","f1_score"])
    pivot.to_csv(AUDIT / "comparison_pivot.csv")
    print(pivot.round(4).to_string())

    # ---------- 10. Limitations ----------
    limitations = pd.DataFrame([
        {"limitation":"Synthetic/augmented dominance","detail":"49,000 of 50,000 rows are Synthetic_Augmented (98%). Only 1,000 Original rows exist. Model performance is dominated by synthetic-data patterns."},
        {"limitation":"No real-world independent test set","detail":"There is no external/independent real student cohort. The 'Original' 1,000 rows may themselves be seed/template records used for augmentation generation."},
        {"limitation":"Augmentation leakage risk","detail":"Even with no exact row duplicates, augmented rows likely follow the same generative rules/distribution as originals; random splits overestimate generalization."},
        {"limitation":"Label construction is rule-based/deterministic","detail":"At_Risk_Flag is deterministically determined by Risk_Level/Early_Warning_Alert (and their combo with Performance_Category). This makes the label a proxy/rule outcome, not an independently observed real-world event."},
        {"limitation":"Near-perfect separability suggests synthetic label structure","detail":"Tree models achieve ~100% accuracy on leakage-safe features, indicating the label is highly separable from in-semester features in this synthetic dataset; unlikely to hold on messy real data."},
        {"limitation":"No temporal validation","detail":"All records are Academic_Year 2026-27 with no time-based holdout. Real early-warning systems require future-cohort/next-semester validation."},
        {"limitation":"Small real-only sample","detail":"Original-only evaluation uses 1,000 rows (800 train / 200 test), which is too small for stable performance estimates (high variance)."},
        {"limitation":"No external validity","detail":"Results cannot be claimed as real-world accuracy without independent real student data from a different cohort/institution/time period."},
        {"limitation":"Possible target proxy through correlated features","detail":"Features like CGPA/attendance/backlogs/assessment averages are strongly correlated with at-risk status; they may act as proxies for the same underlying rule used to construct labels."},
    ])
    limitations.to_csv(AUDIT / "limitations.csv", index=False)

    # ---------- Report ----------
    report_path = AUDIT / "validation_audit_report.xlsx"
    with pd.ExcelWriter(report_path, engine="openpyxl") as w:
        creation_audit.to_excel(w, sheet_name="1_Data_Origin_Audit", index=False)
        origin_summary.to_excel(w, sheet_name="1_Origin_Summary", index=False)
        origin_target.to_excel(w, sheet_name="1_Origin_Target", index=False)
        random_overlap.to_excel(w, sheet_name="2_Random_Split_Overlap", index=False)
        results_df.to_excel(w, sheet_name="3_7_All_Validation_Results", index=False)
        cv_df.to_excel(w, sheet_name="4_Cross_Validation", index=False)
        enc_df.to_excel(w, sheet_name="5_Feature_Target_Encoding", index=False)
        rule_df.to_excel(w, sheet_name="6_Target_Rule_Investigation", index=False)
        comp.to_excel(w, sheet_name="9_Comparison", index=False)
        limitations.to_excel(w, sheet_name="10_Limitations", index=False)
    print(f"\nSaved report: {report_path}")
    print("Saved files:", [p.name for p in sorted(AUDIT.glob('*'))])


if __name__ == "__main__":
    main()
