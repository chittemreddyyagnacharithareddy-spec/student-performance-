
from pathlib import Path
import pandas as pd
import joblib

# -----------------------------------------
# 1. File paths
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "output" / "oulad_features" / "oulad_week4_features.csv"

MODEL_FILE = BASE_DIR / "output" / "oulad_model_results" / "random_forest.joblib"

DROP_COLUMNS = [
    "id_student",
    "code_module",
    "code_presentation",
    "At_Risk"
]


# -----------------------------------------
# 2. Load dataset and trained model
# -----------------------------------------

def load_system():

    print("Loading student dataset...")

    df = pd.read_csv(DATA_FILE)

    print("Loading trained Random Forest model...")

    model = joblib.load(MODEL_FILE)

    feature_columns = [
        column for column in df.columns
        if column not in DROP_COLUMNS
    ]

    return df, model, feature_columns


# -----------------------------------------
# 3. Predict an individual student
# -----------------------------------------

def predict_student(student_data, model, feature_columns):

    # Create input in the exact training feature order
    input_df = pd.DataFrame(
        [student_data],
        columns=feature_columns
    )

    # Predict class
    prediction = model.predict(input_df)[0]

    # Get probability for At_Risk = 1
    probabilities = model.predict_proba(input_df)[0]

    classes = list(model.classes_)
    risk_index = classes.index(1)

    risk_probability = probabilities[risk_index] * 100

    if int(prediction) == 1:
        status = "AT RISK"
    else:
        status = "NOT AT RISK"

    return {
        "prediction": int(prediction),
        "status": status,
        "risk_probability": round(float(risk_probability), 2)
    }


# -----------------------------------------
# 4. Main program
# -----------------------------------------

def main():

    df, model, feature_columns = load_system()

    print("\n================================")
    print("STUDENT PERFORMANCE PREDICTION")
    print("================================")

    print("Total student records:", len(df))
    print("Model input features:", len(feature_columns))

    print("\nSample student records:")
    print(df[["id_student", "code_module", "code_presentation"]].head(10).to_string())

    while True:

        choice = input(
            "\nEnter dataset row number (0 to "
            + str(len(df) - 1)
            + ") or Q to quit: "
        ).strip()

        if choice.lower() == "q":
            print("Prediction system closed.")
            break

        if not choice.isdigit():
            print("Please enter a valid row number.")
            continue

        row_index = int(choice)

        if row_index < 0 or row_index >= len(df):
            print("Invalid row number.")
            continue

        # Exclude identifiers and actual target
        student_data = (
            df.iloc[row_index][feature_columns].to_dict()
        )

        result = predict_student(
            student_data,
            model,
            feature_columns
        )

        actual_value = int(df.iloc[row_index]["At_Risk"])

        print("\n----------- PREDICTION RESULT -----------")
        print("Dataset row:", row_index)
        print("Actual At_Risk value:", actual_value)
        print("Predicted result:", result["status"])
        print(
            "At-Risk probability:",
            str(result["risk_probability"]) + "%"
        )
        print("----------------------------------------")


if __name__ == "__main__":
    main()
