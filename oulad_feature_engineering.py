
from pathlib import Path
import sqlite3
import json
import pandas as pd
import numpy as np

# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_DIR = Path(
    r"C:\Users\c.charithareddy\Downloads\open+university+learning+analytics+dataset"
)

OUT_DIR = Path(
    r"C:\Users\c.charithareddy\OneDrive\Desktop\Documents\Default Project\output\oulad_features"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

CUTOFF_DAY = 28
CHUNK_SIZE = 250_000

KEYS = ["code_module", "code_presentation", "id_student"]


def read_csv(name):
    return pd.read_csv(DATA_DIR / name, na_values=["?"])


# --------------------------------------------------
# 1. LOAD SMALL TABLES
# --------------------------------------------------

def load_base():

    print("Loading OULAD tables...")

    info = read_csv("studentInfo.csv")
    reg = read_csv("studentRegistration.csv")
    courses = read_csv("courses.csv")
    assessments = read_csv("assessments.csv")
    sa = read_csv("studentAssessment.csv")

    for col in ["date_registration", "date_unregistration"]:
        reg[col] = pd.to_numeric(reg[col], errors="coerce")

    for col in ["num_of_prev_attempts", "studied_credits"]:
        info[col] = pd.to_numeric(info[col], errors="coerce")

    courses["module_presentation_length"] = pd.to_numeric(
        courses["module_presentation_length"], errors="coerce"
    )

    assessments["date"] = pd.to_numeric(
        assessments["date"], errors="coerce"
    )
    assessments["weight"] = pd.to_numeric(
        assessments["weight"], errors="coerce"
    )

    sa["date_submitted"] = pd.to_numeric(
        sa["date_submitted"], errors="coerce"
    )
    sa["score"] = pd.to_numeric(sa["score"], errors="coerce")
    sa["is_banked"] = pd.to_numeric(
        sa["is_banked"], errors="coerce"
    )

    # Join registration information
    base = info.merge(
        reg,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    # Week-4 prediction cohort:
    # Student must have registered by cutoff.
    # Exclude students already withdrawn by cutoff.
    active = (
        base["date_registration"].notna()
        & (base["date_registration"] <= CUTOFF_DAY)
        & (
            base["date_unregistration"].isna()
            | (base["date_unregistration"] > CUTOFF_DAY)
        )
    )

    base = base.loc[active].copy()

    # Create target
    target_map = {
        "Fail": 1,
        "Withdrawn": 1,
        "Pass": 0,
        "Distinction": 0
    }

    base["At_Risk"] = (
        base["final_result"].astype("string").str.strip().map(target_map)
    )

    base = base.dropna(subset=["At_Risk"]).copy()
    base["At_Risk"] = base["At_Risk"].astype(int)

    # Keep registration date only.
    # Never use date_unregistration as a model feature.
    base["registration_date"] = base["date_registration"]

    base = base.drop(
        columns=["final_result", "date_registration", "date_unregistration"]
    )

    base = base.merge(
        courses[
            ["code_module", "code_presentation",
             "module_presentation_length"]
        ],
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one"
    )

    print("Eligible Week-4 records:", len(base))
    print("Target distribution:")
    print(base["At_Risk"].value_counts())

    return base, assessments, sa


# --------------------------------------------------
# 2. ASSESSMENT FEATURES
# --------------------------------------------------

def create_assessment_features(base, assessments, sa):

    print("\nCreating assessment features...")

    # Only TMA and CMA. Exams excluded.
    assess = assessments[
        assessments["assessment_type"].isin(["TMA", "CMA"])
        & assessments["date"].notna()
        & (assessments["date"] <= CUTOFF_DAY)
    ].copy()

    due_counts = (
        assess.groupby(["code_module", "code_presentation"])
        .size()
        .rename("assessments_due_by_week4")
        .reset_index()
    )

    base = base.merge(
        due_counts,
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one"
    )

    base["assessments_due_by_week4"] = (
        base["assessments_due_by_week4"].fillna(0)
    )

    sa = sa.merge(
        assess[
            ["id_assessment", "code_module", "code_presentation",
             "assessment_type", "date", "weight"]
        ],
        on="id_assessment",
        how="inner"
    )

    # Only information available by Week 4
    sa = sa[
        sa["date_submitted"].notna()
        & (sa["date_submitted"] <= CUTOFF_DAY)
        & (sa["is_banked"].fillna(0) == 0)
    ].copy()

    # Only scores with actual values are used in score averages.
    rows = []

    for keys, g in sa.groupby(KEYS):

        scores = g["score"].dropna()
        valid = g.dropna(subset=["score"])

        if len(valid):
            weights = valid["weight"].fillna(0)
            if weights.sum() > 0:
                weighted_avg = np.average(
                    valid["score"], weights=weights
                )
            else:
                weighted_avg = valid["score"].mean()
        else:
            weighted_avg = np.nan

        rows.append({
            "code_module": keys[0],
            "code_presentation": keys[1],
            "id_student": keys[2],

            "assessments_submitted_by_week4": len(g),

            "assessments_submitted_on_time_by_week4":
                int((g["date_submitted"] <= g["date"]).sum()),

            "avg_score_by_week4":
                scores.mean() if len(scores) else np.nan,

            "min_score_by_week4":
                scores.min() if len(scores) else np.nan,

            "max_score_by_week4":
                scores.max() if len(scores) else np.nan,

            "std_score_by_week4":
                scores.std() if len(scores) > 1 else (
                    0.0 if len(scores) == 1 else np.nan
                ),

            "avg_days_early_submission_week4":
                (g["date"] - g["date_submitted"]).mean(),

            "total_weight_submitted_by_week4":
                valid["weight"].fillna(0).sum(),

            "weighted_avg_score_by_week4": weighted_avg,

            "score_below_40_count_by_week4":
                int((scores < 40).sum()),

            "score_below_50_count_by_week4":
                int((scores < 50).sum())
        })

    feat = pd.DataFrame(rows)

    if not feat.empty:
        base = base.merge(
            feat,
            on=KEYS,
            how="left",
            validate="one_to_one"
        )

    count_cols = [
        "assessments_submitted_by_week4",
        "assessments_submitted_on_time_by_week4",
        "total_weight_submitted_by_week4",
        "score_below_40_count_by_week4",
        "score_below_50_count_by_week4"
    ]

    for c in count_cols:
        if c not in base.columns:
            base[c] = 0
        base[c] = base[c].fillna(0)

    base["submission_rate_by_week4"] = np.where(
        base["assessments_due_by_week4"] > 0,
        base["assessments_submitted_by_week4"]
        / base["assessments_due_by_week4"],
        np.nan
    )

    return base


# --------------------------------------------------
# 3. MEMORY-SAFE VLE PROCESSING USING SQLITE
# --------------------------------------------------

def create_vle_features(base):

    print("\nProcessing VLE records using disk-based SQLite...")
    print("This step may take some time.")

    db_path = OUT_DIR / "vle_work.sqlite"

    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)

    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-64000")

    conn.execute("""
        CREATE TABLE vle_raw (
            code_module TEXT,
            code_presentation TEXT,
            id_student INTEGER,
            id_site INTEGER,
            date INTEGER,
            sum_click REAL,
            PRIMARY KEY (
                code_module, code_presentation,
                id_student, id_site, date, sum_click
            )
        ) WITHOUT ROWID
    """)

    raw_count = 0
    cutoff_count = 0

    file_path = DATA_DIR / "studentVle.csv"

    usecols = [
        "code_module", "code_presentation",
        "id_student", "id_site", "date", "sum_click"
    ]

    try:

        for chunk in pd.read_csv(
            file_path,
            usecols=usecols,
            chunksize=CHUNK_SIZE
        ):

            raw_count += len(chunk)

            for c in ["id_student", "id_site", "date", "sum_click"]:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce")

            chunk = chunk.dropna(subset=usecols)

            chunk = chunk[
                chunk["date"] <= CUTOFF_DAY
            ].copy()

            cutoff_count += len(chunk)

            if chunk.empty:
                continue

            # Insert exact rows only once, including duplicates
            # that occur across different chunks.
            rows = []

            for r in chunk.itertuples(index=False, name=None):
                rows.append((
                    str(r[0]),
                    str(r[1]),
                    int(r[2]),
                    int(r[3]),
                    int(r[4]),
                    float(r[5])
                ))

            conn.executemany(
                "INSERT OR IGNORE INTO vle_raw VALUES (?, ?, ?, ?, ?, ?)",
                rows
            )

            conn.commit()

            print("VLE rows read:", raw_count)

        unique_count = conn.execute(
            "SELECT COUNT(*) FROM vle_raw"
        ).fetchone()[0]

        print("VLE total rows:", raw_count)
        print("Rows within cutoff:", cutoff_count)
        print("Exact duplicate rows excluded:", cutoff_count - unique_count)

        # Combine different records sharing the same student/site/day.
        conn.execute("""
            CREATE TABLE vle_key AS
            SELECT
                code_module,
                code_presentation,
                id_student,
                id_site,
                date,
                SUM(sum_click) AS sum_click
            FROM vle_raw
            GROUP BY
                code_module, code_presentation,
                id_student, id_site, date
        """)

        conn.commit()

        key_count = conn.execute(
            "SELECT COUNT(*) FROM vle_key"
        ).fetchone()[0]

        print("Aggregated student-site-day records:", key_count)

        # Aggregate all sites into student-day totals.
        conn.execute("""
            CREATE TABLE vle_day AS
            SELECT
                code_module,
                code_presentation,
                id_student,
                date,
                SUM(sum_click) AS daily_clicks
            FROM vle_key
            GROUP BY
                code_module, code_presentation,
                id_student, date
        """)

        conn.commit()

        student_stats = pd.read_sql_query("""
            SELECT
                code_module,
                code_presentation,
                id_student,
                SUM(sum_click) AS vle_total_clicks_week4,
                COUNT(DISTINCT date) AS vle_active_days_week4,
                COUNT(DISTINCT id_site) AS vle_active_sites_week4,
                MAX(sum_click) AS vle_max_clicks_single_day_site_week4,
                SUM(CASE WHEN date < 0 THEN sum_click ELSE 0 END)
                    AS vle_clicks_prestart,
                SUM(CASE WHEN date BETWEEN 22 AND 28
                    THEN sum_click ELSE 0 END)
                    AS vle_clicks_last7_days_week4,
                MIN(date) AS vle_first_active_day,
                MAX(date) AS vle_last_active_day
            FROM vle_key
            GROUP BY code_module, code_presentation, id_student
        """, conn)

        daily_max = pd.read_sql_query("""
            SELECT
                code_module,
                code_presentation,
                id_student,
                MAX(daily_clicks) AS vle_max_clicks_single_day_week4
            FROM vle_day
            GROUP BY code_module, code_presentation, id_student
        """, conn)

        vle_feat = student_stats.merge(
            daily_max,
            on=KEYS,
            how="left",
            validate="one_to_one"
        )

        vle_feat["vle_avg_clicks_per_active_day_week4"] = (
            vle_feat["vle_total_clicks_week4"]
            / vle_feat["vle_active_days_week4"].replace(0, np.nan)
        )

        vle_feat["vle_activity_span_days"] = (
            vle_feat["vle_last_active_day"]
            - vle_feat["vle_first_active_day"]
        )

        base = base.merge(
            vle_feat,
            on=KEYS,
            how="left",
            validate="one_to_one"
        )

        # No activity by Week 4 = zero observed activity.
        zero_cols = [
            "vle_total_clicks_week4",
            "vle_active_days_week4",
            "vle_active_sites_week4",
            "vle_avg_clicks_per_active_day_week4",
            "vle_max_clicks_single_day_site_week4",
            "vle_max_clicks_single_day_week4",
            "vle_clicks_prestart",
            "vle_clicks_last7_days_week4",
            "vle_activity_span_days"
        ]

        for c in zero_cols:
            base[c] = base[c].fillna(0)

        print("VLE feature generation completed.")

        duplicate_report = {
            "raw_rows": int(raw_count),
            "rows_within_cutoff": int(cutoff_count),
            "exact_duplicate_rows_excluded": int(cutoff_count - unique_count),
            "unique_rows_after_exact_deduplication": int(unique_count),
            "rows_after_student_site_day_aggregation": int(key_count),
            "duplicate_handling": (
                "Exact duplicate rows removed using SQLite primary key. "
                "Remaining records sharing student/site/day were summed."
            )
        }

    finally:
        conn.close()

    # Delete temporary database after successful processing.
    if db_path.exists():
        db_path.unlink()

    return base, duplicate_report


# --------------------------------------------------
# 4. SAVE FEATURES AND REPORTS
# --------------------------------------------------

def save_outputs(base, duplicate_report):

    print("\nSaving final feature dataset...")

    id_cols = KEYS
    target = "At_Risk"

    # Remove any accidental target or outcome leakage columns.
    forbidden = [
        "final_result",
        "date_unregistration",
        "unregistered_by_week4",
        "registered_by_week4"
    ]

    base = base.drop(
        columns=[c for c in forbidden if c in base.columns]
    )

    # Ensure identifiers and target are at the end.
    feature_cols = [
        c for c in base.columns
        if c not in id_cols + [target]
    ]

    final_df = base[id_cols + feature_cols + [target]].copy()

    # Save CSV
    csv_path = OUT_DIR / "oulad_week4_features.csv"
    final_df.to_csv(csv_path, index=False)

    # Missing value report
    missing = final_df.isna().sum()
    missing = missing[missing > 0]

    missing_df = missing.rename("missing_count").reset_index()
    missing_df.columns = ["column", "missing_count"]

    if not missing_df.empty:
        missing_df["missing_pct"] = (
            missing_df["missing_count"] / len(final_df) * 100
        ).round(2)

    missing_df.to_csv(
        OUT_DIR / "oulad_missing_values_report.csv",
        index=False
    )

    # Feature dictionary
    descriptions = {
        "At_Risk": "Target: Fail/Withdrawn=1; Pass/Distinction=0",
        "registration_date": "Registration date relative to module start",
        "avg_score_by_week4": "Mean eligible TMA/CMA score by Week 4",
        "weighted_avg_score_by_week4": "Weighted mean eligible assessment score",
        "submission_rate_by_week4": "Submitted assessments divided by assessments due by Week 4",
        "vle_total_clicks_week4": "Total VLE clicks by Week 4; engagement proxy",
        "vle_active_days_week4": "Distinct VLE activity days by Week 4",
        "vle_active_sites_week4": "Distinct VLE sites accessed by Week 4"
    }

    dictionary = []

    for c in final_df.columns:
        if c in id_cols:
            source = "studentInfo.csv"
            note = "Identifier only; exclude from model inputs."
        elif c == target:
            source = "studentInfo.csv final_result"
            note = "Target only; never use as model input."
        elif c.startswith("vle_"):
            source = "studentVle.csv"
            note = "Learning engagement proxy; not attendance or study hours."
        elif "score" in c or "assessment" in c or "submission" in c:
            source = "studentAssessment.csv + assessments.csv"
            note = "Only eligible pre-cutoff TMA/CMA information."
        else:
            source = "studentInfo.csv / courses.csv / studentRegistration.csv"
            note = "Background or course information available by cutoff."

        dictionary.append({
            "feature": c,
            "source": source,
            "description": descriptions.get(c, c.replace("_", " ").title()),
            "model_input": "No" if c in id_cols + [target] else "Yes"
        })

    pd.DataFrame(dictionary).to_csv(
        OUT_DIR / "oulad_feature_dictionary.csv",
        index=False
    )

    # Build report
    report = {
        "prediction_cutoff": "End of Week 4 (day <= 28)",
        "prediction_record": "student-module-presentation",
        "rows": int(len(final_df)),
        "columns": int(len(final_df.columns)),
        "target_distribution": {
            str(k): int(v)
            for k, v in final_df[target].value_counts().items()
        },
        "missing_cells": int(final_df.isna().sum().sum()),
        "vle_duplicate_audit": duplicate_report,
        "leakage_controls": [
            "final_result excluded from input features",
            "Exam scores excluded",
            "Post-cutoff assessments excluded",
            "Post-cutoff VLE activity excluded",
            "Students already withdrawn by Week 4 excluded",
            "Exact VLE duplicate rows removed",
            "VLE records aggregated by student/site/day",
            "Student IDs excluded from model predictors"
        ]
    }

    with open(
        OUT_DIR / "oulad_feature_engineering_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=4)

    report_text = [
        "# OULAD Week-4 Feature Engineering Report",
        "",
        f"- Rows: {len(final_df)}",
        f"- Columns: {len(final_df.columns)}",
        "- Prediction cutoff: End of Week 4 (day <= 28)",
        "- Prediction record: Student-module-presentation",
        "- No synthetic records generated.",
        "- No model training performed.",
        "",
        "## Target distribution",
        final_df[target].value_counts().to_string(),
        "",
        "## Missing values",
        missing_df.to_string(index=False),
        "",
        "## VLE duplicate audit",
        json.dumps(duplicate_report, indent=2),
        "",
        "## Leakage controls",
        *[f"- {x}" for x in report["leakage_controls"]]
    ]

    (OUT_DIR / "oulad_feature_engineering_report.md").write_text(
        "\n".join(report_text),
        encoding="utf-8"
    )

    # Excel report is optional.
    try:
        with pd.ExcelWriter(
            OUT_DIR / "oulad_feature_engineering_report.xlsx",
            engine="openpyxl"
        ) as writer:
            pd.DataFrame(dictionary).to_excel(
                writer, sheet_name="Feature_Dictionary", index=False
            )
            missing_df.to_excel(
                writer, sheet_name="Missing_Values", index=False
            )
            final_df["At_Risk"].value_counts().rename_axis(
                "At_Risk"
            ).reset_index(name="count").to_excel(
                writer, sheet_name="Target_Distribution", index=False
            )

        print("Excel report saved.")

    except ImportError:
        print("openpyxl not installed. Excel report skipped.")

    print("\nFINAL SUMMARY")
    print("=" * 50)
    print("Rows:", len(final_df))
    print("Columns:", len(final_df.columns))
    print("\nTarget distribution:")
    print(final_df[target].value_counts())
    print("\nMissing cells:", final_df.isna().sum().sum())
    print("\nOutput folder:", OUT_DIR)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("OULAD WEEK-4 FEATURE ENGINEERING")
    print("=" * 60)

    base, assessments, sa = load_base()

    base = create_assessment_features(
        base, assessments, sa
    )

    base, duplicate_report = create_vle_features(base)

    save_outputs(base, duplicate_report)

    print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
