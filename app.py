from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model artifacts
artifacts = joblib.load("model/breast_cancer_model.pkl")
model = artifacts['model']
scaler = artifacts['scaler']
features = artifacts['features']  # for reference

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    alert_class = ""

    if request.method == "POST":
        try:
            # Get form values
            values = [
                float(request.form["radius_mean"]),
                float(request.form["texture_mean"]),
                float(request.form["perimeter_mean"]),
                float(request.form["area_mean"]),
                float(request.form["smoothness_mean"]),
            ]

            # Scale input
            input_array = np.array([values])
            input_scaled = scaler.transform(input_array)

            # Predict
            pred = model.predict(input_scaled)[0]
            prob = model.predict_proba(input_scaled)[0]

            if pred == 0:
                prediction = "Malignant"
                probability = f"{prob[0]:.2%}"
                alert_class = "danger"
            else:
                prediction = "Benign"
                probability = f"{prob[1]:.2%}"
                alert_class = "success"

        except Exception as e:
            prediction = f"Error: Invalid input. {str(e)}"
            alert_class = "warning"

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        alert_class=alert_class
    )

if __name__ == "__main__":
    app.run(debug=True)