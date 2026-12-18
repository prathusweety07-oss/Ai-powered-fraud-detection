from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load trained model
model = joblib.load("models/fraud_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return render_template(
            "result.html",
            prediction="No file uploaded."
        )

    file = request.files["file"]

    if file.filename == "":
        return render_template(
            "result.html",
            prediction="Please select a CSV file."
        )

    try:

        # Read uploaded CSV
        data = pd.read_csv(file)

        # Check required columns
        required_columns = [
            "Time","V1","V2","V3","V4","V5","V6","V7",
            "V8","V9","V10","V11","V12","V13","V14",
            "V15","V16","V17","V18","V19","V20","V21",
            "V22","V23","V24","V25","V26","V27","V28",
            "Amount"
        ]

        for col in required_columns:
            if col not in data.columns:
                return render_template(
                    "result.html",
                    prediction=f"Missing column: {col}"
                )

        # Features only
        X = data[required_columns]

        # Predict
        prediction = model.predict(X)

        # Add prediction column
        data["Prediction"] = prediction

        # Convert 0 and 1 into labels
        data["Prediction"] = data["Prediction"].map({
            0: "Legitimate",
            1: "Fraud"
        })

        # Count frauds
        fraud_count = (data["Prediction"] == "Fraud").sum()
        legit_count = (data["Prediction"] == "Legitimate").sum()

        message = (
            f"Total Transactions: {len(data)} | "
            f"Fraud: {fraud_count} | "
            f"Legitimate: {legit_count}"
        )

        # Show only first 20 rows
        table = data.head(20).to_html(
            classes="table table-striped",
            index=False
        )

        return render_template(
            "result.html",
            prediction=message,
            table=table
        )

    except Exception as e:
        return render_template(
            "result.html",
            prediction=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)