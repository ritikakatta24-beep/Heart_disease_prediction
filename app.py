from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model pipeline
model = joblib.load("heart_disease_model.pkl")

# Feature names the model expects
FEATURE_NAMES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker",
    "Stroke", "Diabetes", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age",
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = {name: [float(request.form[name])] for name in FEATURE_NAMES}
        input_df = pd.DataFrame(data)

        prediction = model.predict(input_df)[0]

        if prediction == 1:
            result = "⚠️ High Risk of Heart Disease"
            risk_class = "high-risk"
        else:
            result = "💚 Low Risk — Your Heart Looks Healthy!"
            risk_class = "low-risk"

        return render_template("index.html", result=result, risk_class=risk_class)

    except Exception as e:
        return render_template(
            "index.html", result=f"❌ Error: {str(e)}", risk_class="error"
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
