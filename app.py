import csv
import io
from pathlib import Path
import math
import sqlite3

import joblib
import pandas as pd

from flask import Flask, render_template, request, jsonify, flash, redirect, url_for, Response
from database import (
    initialize_database,
    add_student,
    save_prediction,
    get_dashboard_statistics,
    get_connection,
    student_id_exists,
    add_intervention,
    update_intervention_status,
    get_interventions
)

# -----------------------------------------
# 1. Flask configuration
# -----------------------------------------

app = Flask(__name__)
app.secret_key = "student-early-warning-local-key"

BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = (
    BASE_DIR / "output" / "oulad_model_results"
    / "random_forest.joblib"
)

DATA_FILE = (
    BASE_DIR / "output" / "oulad_features"
    / "oulad_week4_features.csv"
)

MODEL_COMPARISON_FILE = (
    BASE_DIR / "output" / "oulad_model_results"
    / "model_comparison.csv"
)

SHAP_FILE = (
    BASE_DIR / "output" / "oulad_shap_analysis"
    / "shap_feature_importance.csv"
)

DROP_COLUMNS = [
    "id_student",
    "code_module",
    "code_presentation",
    "At_Risk"
]

MODEL_NAME = "Random Forest"


# -----------------------------------------
# 2. Load trained ML model and dataset
# -----------------------------------------

print("Loading trained Random Forest model...")

if not MODEL_FILE.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_FILE}"
    )

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset file not found: {DATA_FILE}"
    )

model = joblib.load(MODEL_FILE)
dataset = pd.read_csv(DATA_FILE)

FEATURE_COLUMNS = [
    col for col in dataset.columns
    if col not in DROP_COLUMNS
]
print("MODEL INPUT FEATURES:", FEATURE_COLUMNS)
NUMERIC_FEATURES = [
    col for col in FEATURE_COLUMNS
    if pd.api.types.is_numeric_dtype(dataset[col])
]

CATEGORICAL_FEATURES = [
    col for col in FEATURE_COLUMNS
    if col not in NUMERIC_FEATURES
]

CATEGORICAL_OPTIONS = {
    col: sorted(
        dataset[col].dropna().astype(str).unique().tolist()
    )
    for col in CATEGORICAL_FEATURES
}

print("Model loaded successfully.")
print("Total model features:", len(FEATURE_COLUMNS))
print("Numeric features:", len(NUMERIC_FEATURES))
print("Categorical features:", len(CATEGORICAL_FEATURES))


# -----------------------------------------
# 3. Load ML comparison results
# -----------------------------------------

print("Loading model comparison results...")

model_comparison_df = pd.read_csv(
    MODEL_COMPARISON_FILE
)

MODEL_METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC"
]

model_comparison_df = model_comparison_df[
    ["Model"] + MODEL_METRICS
].fillna(0)

MODEL_COMPARISON = model_comparison_df.to_dict(
    orient="records"
)

print("Models loaded:", len(MODEL_COMPARISON))

# -----------------------------------------
# 4. Load SHAP feature importance
# -----------------------------------------

print("Loading SHAP feature importance...")

shap_df = pd.read_csv(SHAP_FILE)

shap_df = shap_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
).head(10)

SHAP_FEATURES = []

for _, row in shap_df.iterrows():

    feature_name = str(row["Feature"])

    raw_feature = (
        feature_name
        .replace("numeric__", "")
        .replace("categorical__", "")
    )

    display_name = (
        raw_feature
        .replace("_", " ")
        .title()
    )

    SHAP_FEATURES.append({
        "feature": display_name,
        "raw_feature": raw_feature,
        "importance": float(row["Mean_Absolute_SHAP"])
    })

print("SHAP features loaded:", len(SHAP_FEATURES))



# -----------------------------------------
# 5. Prepare genuine OULAD sample records
# -----------------------------------------

SAMPLE_RECORDS = (
    dataset.sample(
        n=min(100, len(dataset)),
        random_state=42
    )
    .reset_index(drop=True)
)

SAMPLE_STUDENTS = []

for index, row in SAMPLE_RECORDS.iterrows():

    SAMPLE_STUDENTS.append({
        "index": index,
        "student_id": str(row["id_student"]),
        "module": str(row["code_module"]),
        "presentation": str(row["code_presentation"])
    })

print("Sample student records loaded:", len(SAMPLE_RECORDS))

initialize_database()

# -----------------------------------------
# 6. Prediction function
# -----------------------------------------


def predict_student(student_data):

    input_df = pd.DataFrame(
        [student_data],
        columns=FEATURE_COLUMNS
    )

    probabilities = model.predict_proba(input_df)[0]

    risk_index = list(model.classes_).index(1)

    risk_probability = float(
        probabilities[risk_index] * 100
    )

    # Use 50% as the project classification threshold.
    status = (
        "AT RISK"
        if risk_probability >= 50
        else "NOT AT RISK"
    )

    return status, round(risk_probability, 2)



# -----------------------------------------
# 7. Individual student risk explanation
# -----------------------------------------


def explain_student(student_data, probability):

    explanations = []
    recommendations = []

    # -----------------------------------------
    # 1. Determine risk level
    # -----------------------------------------
    if probability >= 70:
        risk_level = "HIGH"
    elif probability >= 40:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"

    risk_indicators = [
        "submission_rate_by_week4",
        "vle_active_days_week4",
        "avg_score_by_week4",
        "weighted_avg_score_by_week4",
        "min_score_by_week4",
        "max_score_by_week4",
        "vle_total_clicks_week4",
        "vle_last_active_day"
    ]

    # -----------------------------------------
    # 2. Compare student values with medians
    # -----------------------------------------
    for item in SHAP_FEATURES:

        column = item["raw_feature"]

        if column not in risk_indicators:
            continue

        if column not in dataset.columns:
            continue

        if column not in NUMERIC_FEATURES:
            continue

        value = student_data.get(column)

        if value is None or pd.isna(value):
            continue

        try:
            student_value = float(value)

            median_value = float(
                pd.to_numeric(
                    dataset[column],
                    errors="coerce"
                ).median()
            )

        except (ValueError, TypeError):
            continue

        if not math.isfinite(student_value) or not math.isfinite(median_value):
            continue

        if student_value < median_value:
            comparison = "Below dataset median"

        elif student_value > median_value:
            comparison = "Above dataset median"

        else:
            comparison = "Equal to dataset median"

        explanations.append({
            "feature": item["feature"],
            "raw_feature": column,
            "value": round(student_value, 2),
            "median": round(median_value, 2),
            "comparison": comparison
        })

    # -----------------------------------------
    # 3. Identify weak academic indicators
    # -----------------------------------------
    below_features = {
        item["raw_feature"]
        for item in explanations
        if item["comparison"] == "Below dataset median"
    }

    # Academic performance recommendation
    score_features = {
        "avg_score_by_week4",
        "weighted_avg_score_by_week4",
        "min_score_by_week4",
        "max_score_by_week4"
    }

    if below_features.intersection(score_features):

        recommendations.append(
            "Provide additional academic support, practice tests "
            "and subject-wise revision based on assessment performance."
        )

    # Assignment submission recommendation
    if "submission_rate_by_week4" in below_features:

        recommendations.append(
            "Monitor assignment completion and encourage the student "
            "to submit assignments within the deadlines."
        )

    # Online learning engagement recommendation
    engagement_features = {
        "vle_active_days_week4",
        "vle_total_clicks_week4"
    }

    if below_features.intersection(engagement_features):

        recommendations.append(
            "Encourage regular participation in online learning "
            "activities and monitor VLE engagement."
        )

    # Recent online activity recommendation
    if "vle_last_active_day" in below_features:

        recommendations.append(
            "Check the student's recent online learning activity "
            "and encourage regular use of learning resources."
        )

    # -----------------------------------------
    # 4. Risk-level-based recommendations
    # -----------------------------------------
    if risk_level == "HIGH":

        recommendations.append(
            "Arrange priority academic mentoring and schedule "
            "regular follow-up meetings with the student."
        )

        recommendations.append(
            "Inform the academic mentor and monitor the student's "
            "progress before the final examinations."
        )

    elif risk_level == "MODERATE":

        recommendations.append(
            "Schedule periodic academic reviews and provide "
            "additional guidance in weaker performance areas."
        )

    else:

        if not recommendations:

            recommendations.append(
                "Continue regular academic monitoring and encourage "
                "the student to maintain consistent performance."
            )

        else:

            recommendations.append(
                "Continue monitoring academic progress to maintain "
                "the student's current performance."
            )

    # -----------------------------------------
    # 5. Remove duplicate recommendations
    # -----------------------------------------
    recommendations = list(dict.fromkeys(recommendations))

    # -----------------------------------------
    # 6. Handle unavailable indicators
    # -----------------------------------------
    if not explanations:

        explanations.append({
            "feature": "Academic indicator data is unavailable",
            "raw_feature": "",
            "value": None,
            "median": None,
            "comparison": "Not available"
        })

        recommendations.append(
            "Review the student's academic records manually "
            "before making intervention decisions."
        )

    return risk_level, explanations, recommendations




# -----------------------------------------
# 8. Dashboard
# -----------------------------------------

@app.route("/")
def dashboard():

    stats = get_dashboard_statistics()

    total_predictions = (
        stats["at_risk"] + stats["not_at_risk"]
    )

    risk_percentage = (
        round(
            stats["at_risk"] / total_predictions * 100,
            2
        )
        if total_predictions > 0
        else 0
    )

    connection = get_connection()

    try:

        recent = connection.execute("""
            SELECT
                students.student_id,
                students.student_name,
                predictions.predicted_status,
                predictions.risk_probability,
                predictions.created_at
            FROM predictions
            JOIN students
                ON students.id = predictions.student_record_id
            ORDER BY predictions.id DESC
            LIMIT 10
        """).fetchall()

    finally:
        connection.close()

    return render_template(
        "dashboard.html",
        total_predictions=total_predictions,
        at_risk_count=stats["at_risk"],
        not_at_risk_count=stats["not_at_risk"],
        risk_percentage=risk_percentage,
        recent_predictions=recent,
        model_comparison=MODEL_COMPARISON,
        shap_features=SHAP_FEATURES
    )

# -----------------------------------------
# Prediction History
# -----------------------------------------

@app.route("/prediction-history")
def prediction_history():

    connection = get_connection()

    try:
        history = connection.execute("""
            SELECT
                students.student_id,
                students.student_name,
                predictions.predicted_status,
                predictions.risk_probability,
                predictions.model_name,
                predictions.created_at
            FROM predictions
            JOIN students
                ON students.id = predictions.student_record_id
            ORDER BY predictions.id DESC
        """).fetchall()

    finally:
        connection.close()

    return render_template(
        "prediction_history.html",
        history=history
    )

# -----------------------------------------
# Export Prediction History to CSV
# -----------------------------------------

@app.route("/export-predictions")
def export_predictions():

    connection = get_connection()

    try:
        records = connection.execute("""
            SELECT
                students.student_id,
                students.student_name,
                predictions.predicted_status,
                predictions.risk_probability,
                predictions.model_name,
                predictions.created_at
            FROM predictions
            JOIN students
                ON students.id = predictions.student_record_id
            ORDER BY predictions.id DESC
        """).fetchall()

    finally:
        connection.close()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Student ID",
        "Student Name",
        "Predicted Status",
        "Risk Probability",
        "Model",
        "Prediction Date"
    ])

    for record in records:
        writer.writerow(list(record))

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=prediction_history.csv"
        }
    )


# -----------------------------------------
# 9. OULAD sample student API
# -----------------------------------------

@app.route("/sample-student/<int:sample_index>")
def get_sample_student(sample_index):

    if sample_index < 0 or sample_index >= len(SAMPLE_RECORDS):

        return jsonify({
            "error": "Invalid sample student"
        }), 404

    row = SAMPLE_RECORDS.iloc[sample_index]

    student_data = {}

    for feature in FEATURE_COLUMNS:

        value = row[feature]

        if pd.isna(value):
            student_data[feature] = None

        elif hasattr(value, "item"):
            student_data[feature] = value.item()

        else:
            student_data[feature] = value

    return jsonify({
        "student_id": str(row["id_student"]),
        "module": str(row["code_module"]),
        "presentation": str(row["code_presentation"]),
        "features": student_data
    })


#
# -----------------------------------------
# 10. Student prediction and registration
# -----------------------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():

    
    if request.method == "GET":
        return render_template(
            "predict.html",
            sample_students=SAMPLE_STUDENTS,
            categorical_features=CATEGORICAL_FEATURES,
            numeric_features=NUMERIC_FEATURES,
            categorical_options=CATEGORICAL_OPTIONS
        )

    try:

        # -----------------------------------------
        # 1. Basic student details
        # -----------------------------------------
        student_id = request.form.get("student_id", "").strip()
        student_name = request.form.get("student_name", "").strip()
        department = request.form.get("department", "").strip()
        academic_year = request.form.get("academic_year", "").strip()
        semester = request.form.get("semester", "").strip()

        if not all([student_id, student_name, department, academic_year, semester]):
            raise ValueError("Please fill all required student details.")

        if student_id_exists(student_id):
            raise ValueError(
                f"Student ID {student_id} already exists. "
                "Please enter a different Student ID."
            )

        # -----------------------------------------
        # 2. Personal information
        # -----------------------------------------
        personal_gender = request.form.get("personal_gender", "").strip()
        date_of_birth = request.form.get("date_of_birth", "").strip()
        course = request.form.get("course", "").strip()
        year_of_study = request.form.get("year_of_study", "").strip()
        section = request.form.get("section", "").strip()

        previous_semester_gpa_raw = request.form.get(
            "previous_semester_gpa", ""
        ).strip()

        previous_semester_result = request.form.get(
            "previous_semester_result", ""
        ).strip()

        number_of_backlogs_raw = request.form.get(
            "number_of_backlogs", "0"
        ).strip()

        email = request.form.get("email", "").strip()
        guardian_name = request.form.get("guardian_name", "").strip()
        guardian_contact = request.form.get("guardian_contact", "").strip()

        previous_semester_gpa = None
        if previous_semester_gpa_raw:
            previous_semester_gpa = float(previous_semester_gpa_raw)

            if not math.isfinite(previous_semester_gpa):
                raise ValueError("Invalid Previous Semester GPA.")

            if not 0 <= previous_semester_gpa <= 10:
                raise ValueError("GPA must be between 0 and 10.")

        number_of_backlogs = 0
        if number_of_backlogs_raw:
            number_of_backlogs = int(number_of_backlogs_raw)

            if number_of_backlogs < 0:
                raise ValueError("Number of backlogs cannot be negative.")

        if email and "@" not in email:
            raise ValueError("Please enter a valid email address.")

        # -----------------------------------------
        # 3. Subject-wise marks validation
        # -----------------------------------------
        def get_subject_values(field_name):
            values = request.form.getlist(field_name + "[]")

            if not values:
                values = request.form.getlist(field_name)

            return values

        subject_names = get_subject_values("subject_name")
        internal_values = get_subject_values("internal_marks")
        assignment_values = get_subject_values("assignment_marks")
        external_values = get_subject_values("external_marks")
        total_values = get_subject_values("total_marks")
        max_values = get_subject_values("max_marks")

        subject_count = max(
            len(subject_names),
            len(internal_values),
            len(assignment_values),
            len(external_values),
            len(total_values),
            len(max_values)
        )

        subject_records = []
        seen_subjects = set()

        for index in range(subject_count):
            def get_value(values):
                return values[index].strip() if index < len(values) else ""

            subject_name = get_value(subject_names)
            internal_raw = get_value(internal_values)
            assignment_raw = get_value(assignment_values)
            external_raw = get_value(external_values)
            total_raw = get_value(total_values)
            max_raw = get_value(max_values)

            row_values = [
                subject_name,
                internal_raw,
                assignment_raw,
                external_raw,
                total_raw,
                max_raw
            ]

            # Ignore a completely empty subject row.
            if not any(row_values):
                continue

            # All fields are required for a partially filled row.
            if not all(row_values):
                raise ValueError(
                    f"Please complete all marks fields for subject row {index + 1}."
                )

            subject_key = subject_name.casefold()

            if subject_key in seen_subjects:
                raise ValueError(
                    f"Duplicate subject name found: {subject_name}"
                )

            seen_subjects.add(subject_key)

            try:
                internal = float(internal_raw)
                assignment = float(assignment_raw)
                external = float(external_raw)
                entered_total = float(total_raw)
                max_marks = float(max_raw)
            except ValueError:
                raise ValueError(
                    f"Enter valid numeric marks for {subject_name}."
                )

            marks = [
                internal,
                assignment,
                external,
                entered_total,
                max_marks
            ]

            if not all(math.isfinite(mark) for mark in marks):
                raise ValueError(
                    f"Invalid marks entered for {subject_name}."
                )

            if any(mark < 0 for mark in marks):
                raise ValueError(
                    f"Marks cannot be negative for {subject_name}."
                )

            if max_marks != 100:
                raise ValueError(
                    f"Maximum marks for {subject_name} must be 100."
                )

            if internal > 25:
                raise ValueError(
                    f"Internal marks for {subject_name} cannot exceed 25."
                )

            if assignment > 5:
                raise ValueError(
                    f"Assignment marks for {subject_name} cannot exceed 5."
                )

            if external > 70:
                raise ValueError(
                    f"External marks for {subject_name} cannot exceed 70."
                )

            calculated_total = internal + assignment + external

            if calculated_total > max_marks:
                raise ValueError(
                    f"Total marks for {subject_name} cannot exceed 100."
                )

            if abs(entered_total - calculated_total) > 0.01:
                raise ValueError(
                    f"Total marks for {subject_name} do not match "
                    "Internal + Assignment + External marks."
                )

            subject_records.append({
                "subject_name": subject_name,
                "internal_marks": internal,
                "assignment_marks": assignment,
                "external_marks": external,
                "total_marks": calculated_total,
                "max_marks": max_marks,
                "semester": semester
            })

        
        # -----------------------------------------
        # 4. Read and validate ML model features
        # -----------------------------------------
        input_data = {}

        for feature in FEATURE_COLUMNS:
            raw_value = request.form.get(feature, "").strip()

            if raw_value == "":
                raise ValueError(
                    f"Please enter a value for {feature.replace('_', ' ').title()}."
                )

            if feature in NUMERIC_FEATURES:
                try:
                    value = float(raw_value)
                except ValueError:
                    raise ValueError(
                        f"Invalid numeric value for {feature}."
                    )

                if not math.isfinite(value):
                    raise ValueError(
                        f"Invalid numeric value for {feature}."
                    )

                input_data[feature] = value

            else:
                if feature in CATEGORICAL_OPTIONS:
                    if raw_value not in CATEGORICAL_OPTIONS[feature]:
                        raise ValueError(
                            f"Invalid value selected for {feature}."
                        )

                input_data[feature] = raw_value

        # -----------------------------------------
        # 5. Predict using Random Forest
        # -----------------------------------------
        predicted_status, risk_probability = predict_student(input_data)

        # -----------------------------------------
        # 6. Generate individual explanation
        # -----------------------------------------
        risk_level, explanations, recommendations = explain_student(
            input_data,
            risk_probability
        )

        prediction_result = {
           "predicted_status": predicted_status,
           "risk_probability": risk_probability,
           "risk_level": risk_level,
           "model_name": MODEL_NAME
        }

        explanation = {
            "risk_level": risk_level,
            "explanations": explanations,
            "recommendations": recommendations
        }

        # -----------------------------------------
        # 7. Save student details
        # -----------------------------------------
        record_id = add_student(
            student_id=student_id,
            student_name=student_name,
            department=department,
            academic_year=academic_year,
            semester=semester,
            gender=personal_gender,
            date_of_birth=date_of_birth,
            course=course,
            year_of_study=year_of_study,
            section=section,
            previous_semester_gpa=previous_semester_gpa,
            previous_semester_result=previous_semester_result,
            number_of_backlogs=number_of_backlogs,
            email=email,
            guardian_name=guardian_name,
            guardian_contact=guardian_contact
        )
        # -----------------------------------------
        # 8. Save prediction result
        # -----------------------------------------
        save_prediction(
            record_id,
            predicted_status,
            risk_probability,
            MODEL_NAME
        )

        # -----------------------------------------
        # 9. Save subject-wise marks
        # -----------------------------------------
        if subject_records:
            conn = get_connection()

            try:
                cursor = conn.cursor()

                for subject in subject_records:
                    cursor.execute("""
                        INSERT INTO subject_marks (
                            student_record_id,
                            subject_name,
                            internal_marks,
                            assignment_marks,
                            external_marks,
                            total_marks,
                            max_marks,
                            semester
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(student_record_id, subject_name, semester)
                        DO UPDATE SET
                            internal_marks = excluded.internal_marks,
                            assignment_marks = excluded.assignment_marks,
                            external_marks = excluded.external_marks,
                            total_marks = excluded.total_marks,
                            max_marks = excluded.max_marks
                    """, (
                        record_id,
                        subject["subject_name"],
                        subject["internal_marks"],
                        subject["assignment_marks"],
                        subject["external_marks"],
                        subject["total_marks"],
                        subject["max_marks"],
                        subject["semester"]
                    ))

                conn.commit()

            finally:
                conn.close()

                # -----------------------------------------
        # 10. Display prediction result
        # -----------------------------------------
        return render_template(
            "result.html",
            student_id=student_id,
            student_name=student_name,
            prediction=prediction_result,
            risk_probability=risk_probability,
            risk_level=risk_level,
            explanation=explanation,
            subject_records=subject_records
        )

    except (ValueError, TypeError, sqlite3.Error) as error:

        flash(str(error), "error")

        return redirect(url_for("predict"))
# -----------------------------------------
# 11. Student records
# -----------------------------------------

@app.route("/students")
def students():

    connection = get_connection()

    try:

        records = connection.execute("""
            SELECT *
            FROM students
            ORDER BY id DESC
        """).fetchall()

    finally:
        connection.close()

    return render_template(
        "students.html",
        students=records
    )


# -----------------------------------------
# 12. Teacher Dashboard
# -----------------------------------------

@app.route("/teacher-dashboard")

def teacher_dashboard():

    connection = get_connection()

    try:

        records = connection.execute("""
            SELECT
                s.*,
                p.predicted_status,
                p.risk_probability,
                p.model_name,
                p.created_at AS prediction_date
            FROM students s
            LEFT JOIN predictions p
                ON p.id = (
                    SELECT MAX(p2.id)
                    FROM predictions p2
                    WHERE p2.student_record_id = s.id
                )
            ORDER BY s.id DESC
        """).fetchall()

        # ---------------------------------
        # Student-wise Weakest Subject
        # ---------------------------------

        subject_records = connection.execute("""
            SELECT
                sm.student_record_id,
                sm.subject_name,
                sm.semester,
                sm.total_marks,
                sm.max_marks
            FROM subject_marks sm
            WHERE sm.max_marks > 0
            ORDER BY sm.student_record_id
        """).fetchall()

        weakest_subjects = {}

        for subject in subject_records:

            student_id = subject["student_record_id"]

            percentage = (
                float(subject["total_marks"]) /
                float(subject["max_marks"])
            ) * 100

            if (
                student_id not in weakest_subjects
                or percentage < weakest_subjects[student_id]["percentage"]
            ):

                weakest_subjects[student_id] = {
                    "subject_name": subject["subject_name"],
                    "semester": subject["semester"],
                    "percentage": round(percentage, 2)
                }

    finally:
        connection.close()

    total_students = len(records)

    predicted_students = [
        r for r in records
        if r["risk_probability"] is not None
    ]

    high_risk = sum(
        1 for r in predicted_students
        if float(r["risk_probability"]) >= 70
    )

    moderate_risk = sum(
        1 for r in predicted_students
        if 40 <= float(r["risk_probability"]) < 70
    )

    low_risk = sum(
        1 for r in predicted_students
        if float(r["risk_probability"]) < 40
    )

    return render_template(
        "teacher_dashboard.html",
        students=records,
        total_students=total_students,
        predicted_students=len(predicted_students),
        high_risk=high_risk,
        moderate_risk=moderate_risk,
        low_risk=low_risk,
        weakest_subjects=weakest_subjects
    )



# -----------------------------------------
# 13. Subject Marks Entry
# -----------------------------------------

@app.route("/subject-marks", methods=["GET", "POST"])
def subject_marks():

    connection = get_connection()

    try:

        if request.method == "POST":

            student_record_id = request.form.get(
                "student_record_id", ""
            ).strip()

            subject_name = request.form.get(
                "subject_name", ""
            ).strip()

            semester = request.form.get(
                "semester", ""
            ).strip()

            if not student_record_id.isdigit():
                raise ValueError(
                    "Please select a valid student."
                )

            if not subject_name or not semester:
                raise ValueError(
                    "Please complete all required details."
                )

            # Validate marks

            try:

                internal_marks = float(
                    request.form.get("internal_marks", "")
                )

                assignment_marks = float(
                    request.form.get("assignment_marks", "")
                )

                external_marks = float(
                    request.form.get("external_marks", "")
                )

                total_marks = float(
                    request.form.get("total_marks", "")
                )

                max_marks = float(
                    request.form.get("max_marks", "")
                )

            except ValueError:

                raise ValueError(
                    "Please enter valid numbers for all marks."
                )

            values = [
                internal_marks,
                assignment_marks,
                external_marks,
                total_marks,
                max_marks
            ]

            if not all(math.isfinite(v) for v in values):
                raise ValueError(
                    "Marks must be valid finite numbers."
                )

            if any(v < 0 for v in values):
                raise ValueError(
                    "Marks cannot be negative."
                )
            if max_marks <= 0:
                raise ValueError(
                    "Maximum marks must be greater than zero."
                )

            if any(v > max_marks for v in values[:-1]):
                raise ValueError(
                    "Individual marks cannot exceed maximum marks."
                )

            if total_marks > max_marks:
                raise ValueError(
                    "Total marks cannot exceed maximum marks."
                )

            # Verify student exists

            student = connection.execute("""
                SELECT id
                FROM students
                WHERE id = ?
            """, (int(student_record_id),)).fetchone()

            if student is None:
                raise ValueError(
                    "Selected student does not exist."
                )

  
            # Save or update subject marks

            connection.execute("""
                INSERT INTO subject_marks (
                    student_record_id,
                    subject_name,
                    internal_marks,
                    assignment_marks,
                    external_marks,
                    total_marks,
                    max_marks,
                    semester
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)

                ON CONFLICT(
                    student_record_id,
                    subject_name,
                    semester
                )
                DO UPDATE SET
                    internal_marks = excluded.internal_marks,
                    assignment_marks = excluded.assignment_marks,
                    external_marks = excluded.external_marks,
                    total_marks = excluded.total_marks,
                    max_marks = excluded.max_marks
            """, (
                int(student_record_id),
                subject_name,
                internal_marks,
                assignment_marks,
                external_marks,
                total_marks,
                max_marks,
                semester
            ))

            connection.commit()

            flash(
                "Subject marks saved or updated successfully!",
                "success"
            )



            flash(
                "Subject marks saved successfully!",
                "success"
            )

            return redirect(
                url_for("subject_marks")
            )
        # Get registered students

        # Get registered students

        students_list = connection.execute("""
            SELECT
                id,
                student_id,
                student_name
            FROM students
            ORDER BY student_name
        """).fetchall()

        # Get saved subject marks

        marks_records = connection.execute("""
            SELECT
                sm.*,
                s.student_id,
                s.student_name
            FROM subject_marks sm
            JOIN students s
                ON s.id = sm.student_record_id
            ORDER BY sm.id DESC
        """).fetchall()

        return render_template(
            "subject_marks.html",
            students=students_list,
            marks_records=marks_records
        )
    finally:
        connection.close()

# -----------------------------------------
# 14. Teacher Intervention Management
# -----------------------------------------

@app.route("/interventions", methods=["GET", "POST"])
def interventions():

    if request.method == "POST":

        try:
            student_record_id = request.form.get(
                "student_record_id", ""
            ).strip()

            subject_name = request.form.get(
                "subject_name", ""
            ).strip()

            intervention_type = request.form.get(
                "intervention_type", ""
            ).strip()

            description = request.form.get(
                "description", ""
            ).strip()

            assigned_by = request.form.get(
                "assigned_by", ""
            ).strip()

            start_date = request.form.get(
                "start_date", ""
            ).strip()

            due_date = request.form.get(
                "due_date", ""
            ).strip()

            if not student_record_id.isdigit():
                raise ValueError("Please select a valid student.")

            if not intervention_type or not description:
                raise ValueError("Please complete required fields.")

            add_intervention(
                student_record_id=int(student_record_id),
                subject_name=subject_name,
                intervention_type=intervention_type,
                description=description,
                assigned_by=assigned_by,
                start_date=start_date,
                due_date=due_date
            )

            flash("Teacher intervention added successfully!", "success")

        except (ValueError, TypeError, sqlite3.Error) as error:
            flash(str(error), "error")

        return redirect(url_for("interventions"))

    connection = get_connection()

    try:
        students_list = connection.execute("""
            SELECT id, student_id, student_name
            FROM students
            ORDER BY student_name
        """).fetchall()

    finally:
        connection.close()

    intervention_records = get_interventions()

    return render_template(
        "interventions.html",
        students=students_list,
        interventions=intervention_records
    )
# -----------------------------------------
# Update Teacher Intervention Status
# -----------------------------------------

@app.route(
    "/update-intervention/<int:intervention_id>",
    methods=["POST"]
)
def update_intervention(intervention_id):

    try:
        status = request.form.get("status", "").strip()

        outcome_notes = request.form.get(
            "outcome_notes", ""
        ).strip()

        update_intervention_status(
            intervention_id=intervention_id,
            status=status,
            outcome_notes=outcome_notes
        )

        flash(
            "Intervention status updated successfully!",
            "success"
        )

    except (ValueError, TypeError, sqlite3.Error) as error:
        flash(str(error), "error")

    return redirect(url_for("interventions"))
# -----------------------------------------
# 14. Run application
# -----------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
