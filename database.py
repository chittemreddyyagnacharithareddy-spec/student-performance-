
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "student_early_warning.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():

    connection = get_connection()
    cursor = connection.cursor()

    # -----------------------------------------
    # 1. Students Table
    # -----------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            student_name TEXT NOT NULL,
            department TEXT,
            academic_year TEXT,
            semester TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # -----------------------------------------
    # 2. Add New Columns to Existing Students
    # -----------------------------------------

    new_columns = {
        "gender": "TEXT",
        "date_of_birth": "TEXT",
        "course": "TEXT",
        "year_of_study": "TEXT",
        "section": "TEXT",
        "previous_semester_gpa": "REAL",
        "previous_semester_result": "TEXT",
        "number_of_backlogs": "INTEGER",
        "email": "TEXT",
        "guardian_name": "TEXT",
        "guardian_contact": "TEXT"
    }

    existing_columns = {
        row["name"]
        for row in cursor.execute(
            "PRAGMA table_info(students)"
        ).fetchall()
    }

    for column, data_type in new_columns.items():

        if column not in existing_columns:
            cursor.execute(
                f"ALTER TABLE students ADD COLUMN {column} {data_type}"
            )

    # -----------------------------------------
    # 3. Predictions Table
    # -----------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_record_id INTEGER NOT NULL,
            predicted_status TEXT NOT NULL,
            risk_probability REAL NOT NULL,
            model_name TEXT DEFAULT 'Random Forest',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(student_record_id) REFERENCES students(id)
        )
    """)

    # -----------------------------------------
    # 4. Subject-wise Marks Table (NEW)
    # -----------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS subject_marks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_record_id INTEGER NOT NULL,
            subject_name TEXT NOT NULL,
            internal_marks REAL,
            assignment_marks REAL,
            external_marks REAL,
            total_marks REAL,
            max_marks REAL,
            semester TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(student_record_id)
            REFERENCES students(id),

            UNIQUE(student_record_id, subject_name, semester)
        )
    """)

    # -----------------------------------------
    # 5. Teacher Intervention Tracking Table
    # -----------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interventions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_record_id INTEGER NOT NULL,
            subject_name TEXT,
            intervention_type TEXT NOT NULL,
            description TEXT NOT NULL,
            assigned_by TEXT,
            start_date TEXT,
            due_date TEXT,
            status TEXT DEFAULT 'Pending',
            outcome_notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(student_record_id)
            REFERENCES students(id)
        )
    """)

    # -----------------------------------------
    # 5. Save Database Changes
    # -----------------------------------------

    connection.commit()
    connection.close()


# -----------------------------------------
# 6. Check Duplicate Student ID
# -----------------------------------------

def student_id_exists(student_id):

    connection = get_connection()

    try:
        result = connection.execute("""
            SELECT id
            FROM students
            WHERE student_id = ?
            LIMIT 1
        """, (student_id,)).fetchone()

        return result is not None

    finally:
        connection.close()


# -----------------------------------------
# 7. Add Student
# -----------------------------------------

def add_student(
    student_id,
    student_name,
    department,
    academic_year,
    semester,
    gender=None,
    date_of_birth=None,
    course=None,
    year_of_study=None,
    section=None,
    previous_semester_gpa=None,
    previous_semester_result=None,
    number_of_backlogs=None,
    email=None,
    guardian_name=None,
    guardian_contact=None
):

    connection = get_connection()

    try:
        cursor = connection.cursor()

        existing = cursor.execute("""
            SELECT id
            FROM students
            WHERE student_id = ?
            LIMIT 1
        """, (student_id,)).fetchone()

        if existing:
            raise ValueError(
                f"Student ID {student_id} already exists."
            )

        cursor.execute("""
            INSERT INTO students (
                student_id,
                student_name,
                department,
                academic_year,
                semester,
                gender,
                date_of_birth,
                course,
                year_of_study,
                section,
                previous_semester_gpa,
                previous_semester_result,
                number_of_backlogs,
                email,
                guardian_name,
                guardian_contact
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            student_id,
            student_name,
            department,
            academic_year,
            semester,
            gender,
            date_of_birth,
            course,
            year_of_study,
            section,
            previous_semester_gpa,
            previous_semester_result,
            number_of_backlogs,
            email,
            guardian_name,
            guardian_contact
        ))

        connection.commit()
        return cursor.lastrowid

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# -----------------------------------------
# 8. Save Prediction
# -----------------------------------------

def save_prediction(student_record_id, status, probability, model_name="Random Forest"):

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO predictions (
                student_record_id,
                predicted_status,
                risk_probability,
                model_name
            )
            VALUES (?, ?, ?, ?)
        """, (
            student_record_id,
            status,
            probability,
            model_name
        ))

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

# -----------------------------------------
# 9. Dashboard Statistics
# -----------------------------------------

def get_dashboard_statistics():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("SELECT COUNT(*) FROM students")
        total_students = cursor.fetchone()[0]

        cursor.execute("""
            SELECT COUNT(*) FROM predictions
            WHERE predicted_status = 'AT RISK'
        """)
        at_risk = cursor.fetchone()[0]

        cursor.execute("""
            SELECT COUNT(*) FROM predictions
            WHERE predicted_status = 'NOT AT RISK'
        """)
        not_at_risk = cursor.fetchone()[0]

        return {
            "total_students": total_students,
            "at_risk": at_risk,
            "not_at_risk": not_at_risk
        }

    finally:
        connection.close()


# -----------------------------------------
# 10. Add Teacher Intervention
# -----------------------------------------

def add_intervention(
    student_record_id,
    subject_name,
    intervention_type,
    description,
    assigned_by=None,
    start_date=None,
    due_date=None
):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO interventions (
                student_record_id,
                subject_name,
                intervention_type,
                description,
                assigned_by,
                start_date,
                due_date,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'Pending')
        """, (
            student_record_id,
            subject_name,
            intervention_type,
            description,
            assigned_by,
            start_date,
            due_date
        ))

        connection.commit()

        return cursor.lastrowid

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

# -----------------------------------------
# 11. Update Intervention Status
# -----------------------------------------

def update_intervention_status(intervention_id, status, outcome_notes=None):

    allowed_statuses = [
        "Pending",
        "In Progress",
        "Completed"
    ]

    if status not in allowed_statuses:
        raise ValueError("Invalid intervention status.")

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            UPDATE interventions
            SET
                status = ?,
                outcome_notes = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
        """, (
            status,
            outcome_notes,
            intervention_id
        ))

        if cursor.rowcount == 0:
            raise ValueError("Intervention record not found.")

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()
        # -----------------------------------------
# 12. Get Teacher Intervention Records
# -----------------------------------------

def get_interventions():

    connection = get_connection()

    try:

        records = connection.execute("""
            SELECT
                i.*,
                s.student_id,
                s.student_name
            FROM interventions i
            JOIN students s
                ON s.id = i.student_record_id
            ORDER BY i.created_at DESC, i.id DESC
        """).fetchall()

        return records

    finally:
        connection.close()

