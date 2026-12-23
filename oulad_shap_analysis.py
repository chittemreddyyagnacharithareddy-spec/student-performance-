
"""
SHAP Explainability for Student Performance Early Warning System
Uses the trained Random Forest pipeline and OULAD Week-4 features.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "output" / "oulad_features" / "oulad_week4_features.csv"
MODEL_FILE = BASE_DIR / "output" / "oulad_model_results" / "random_forest.joblib"
OUTPUT_DIR = BASE_DIR / "output" / "oulad_shap_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "At_Risk"
DROP_COLUMNS = [
    "At_Risk",
    "id_student",
    "code_module",
    "code_presentation"
]

# Keep memory usage low
BACKGROUND_SIZE = 100
EXPLAIN_SIZE = 200
RANDOM_STATE = 42


def main():

    print("Loading OULAD features...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}")

    df = pd.read_csv(DATA_FILE)

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found.")

    print("Dataset shape:", df.shape)

    # --------------------------------------------------
    # 2. Load trained Random Forest pipeline
    # --------------------------------------------------

    print("\nLoading Random Forest model...")

    pipeline = joblib.load(MODEL_FILE)

    if not hasattr(pipeline, "named_steps"):
        raise TypeError(
            "The saved Random Forest file is not a complete sklearn Pipeline."
        )

    print("Pipeline steps:", list(pipeline.named_steps.keys()))

    preprocessor = pipeline.named_steps["preprocessing"]
    rf_model = pipeline.named_steps["model"]

    # --------------------------------------------------
    # 3. Prepare input features
    # --------------------------------------------------

    X = df.drop(
        columns=[col for col in DROP_COLUMNS if col in df.columns]
    )

    # Select a small sample to avoid high RAM usage
    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = min(
        len(X),
        BACKGROUND_SIZE + EXPLAIN_SIZE
    )

    selected_indices = rng.choice(
        len(X),
        size=sample_size,
        replace=False
    )

    sampled_X = X.iloc[selected_indices].copy()

    background_count = min(
        BACKGROUND_SIZE,
        max(1, sample_size // 3)
    )

    background_X = sampled_X.iloc[:background_count]
    explain_X = sampled_X.iloc[background_count:]

    if len(explain_X) == 0:
        raise ValueError("Not enough rows for SHAP explanation.")

    print("Background rows:", len(background_X))
    print("Explanation rows:", len(explain_X))

    # --------------------------------------------------
    # 4. Apply saved preprocessing
    # --------------------------------------------------

    print("\nApplying preprocessing...")

    background_transformed = preprocessor.transform(background_X)
    explain_transformed = preprocessor.transform(explain_X)

    # Convert only small samples to dense arrays
    if hasattr(background_transformed, "toarray"):
        background_transformed = background_transformed.toarray()

    if hasattr(explain_transformed, "toarray"):
        explain_transformed = explain_transformed.toarray()

    background_transformed = np.asarray(
        background_transformed,
        dtype=np.float32
    )

    explain_transformed = np.asarray(
        explain_transformed,
        dtype=np.float32
    )

    feature_names = preprocessor.get_feature_names_out()

    print("Transformed feature count:", len(feature_names))

    # --------------------------------------------------
    # 5. Calculate SHAP values
    # --------------------------------------------------

    print("\nCalculating SHAP values...")
    print("This may take some time.")

    explainer = shap.TreeExplainer(
        rf_model,
        data=background_transformed,
        feature_perturbation="interventional",
        model_output="probability"
    )

    shap_explanation = explainer(explain_transformed)

    values = np.asarray(shap_explanation.values)
    base_values = np.asarray(shap_explanation.base_values)

    # Select positive class: At_Risk = 1
    if values.ndim == 3:
        positive_class_index = list(rf_model.classes_).index(1)
        values = values[:, :, positive_class_index]

    if base_values.ndim == 2:
        positive_class_index = list(rf_model.classes_).index(1)
        base_values = base_values[:, positive_class_index]

    # --------------------------------------------------
    # 6. Global feature importance
    # --------------------------------------------------

    print("\nCreating global feature importance...")

    mean_abs_shap = np.abs(values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": mean_abs_shap
    })

    importance_df = importance_df.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    importance_df.to_csv(
        OUTPUT_DIR / "shap_feature_importance.csv",
        index=False
    )

    print("\nTop 15 SHAP features:")
    print(importance_df.head(15).to_string(index=False))

    # --------------------------------------------------
    # 7. SHAP summary plot
    # --------------------------------------------------

    print("\nSaving SHAP summary plot...")

    shap.summary_plot(
        values,
        explain_transformed,
        feature_names=feature_names,
        max_display=15,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_summary.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    # --------------------------------------------------
    # 8. SHAP bar plot
    # --------------------------------------------------

    print("Saving SHAP bar plot...")

    shap.summary_plot(
        values,
        explain_transformed,
        feature_names=feature_names,
        plot_type="bar",
        max_display=15,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_bar_plot.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    # --------------------------------------------------
    # 9. Individual student explanation
    # --------------------------------------------------

    print("Creating individual student explanation...")

    individual_index = 0

    individual_explanation = shap.Explanation(
        values=values[individual_index],
        base_values=float(np.asarray(base_values).reshape(-1)[individual_index]),
        data=explain_transformed[individual_index],
        feature_names=feature_names
    )

    shap.plots.waterfall(
        individual_explanation,
        max_display=15,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "individual_student_explanation.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    # --------------------------------------------------
    # 10. Save explained student details
    # --------------------------------------------------

    original_index = explain_X.index[individual_index]

    student_details = {
        "dataset_row_index": int(original_index),
        "actual_at_risk_label": int(df.loc[original_index, TARGET]),
        "predicted_at_risk": int(
            pipeline.predict(X.iloc[[original_index]])[0]
        ),
        "predicted_at_risk_probability": float(
            pipeline.predict_proba(X.iloc[[original_index]])[0][
                list(rf_model.classes_).index(1)
            ]
        )
    }

    with open(
        OUTPUT_DIR / "individual_student_prediction.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(student_details, file, indent=4)

    # --------------------------------------------------
    # 11. Save report
    # --------------------------------------------------

    report = {
        "method": "SHAP TreeExplainer",
        "model": "Random Forest",
        "target": "At_Risk",
        "background_rows": int(len(background_X)),
        "explained_rows": int(len(explain_X)),
        "features_explained": int(len(feature_names)),
        "top_feature": str(importance_df.iloc[0]["Feature"]),
        "top_feature_mean_absolute_shap": float(
            importance_df.iloc[0]["Mean_Absolute_SHAP"]
        )
    }

    with open(
        OUTPUT_DIR / "shap_analysis_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n====================================")
    print("SHAP ANALYSIS COMPLETED SUCCESSFULLY")
    print("====================================")
    print("Output folder:", OUTPUT_DIR)
    print("Files generated:")
    print("- shap_feature_importance.csv")
    print("- shap_summary.png")
    print("- shap_bar_plot.png")
    print("- individual_student_explanation.png")
    print("- individual_student_prediction.json")
    print("- shap_analysis_report.json")


if __name__ == "__main__":
    main()
