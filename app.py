from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
with open("heart_disease_model.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect form data
        features = [
            float(request.form["age"]),
            float(request.form["sex"]),
            float(request.form["cp"]),
            float(request.form["trestbps"]),
            float(request.form["chol"]),
            float(request.form["fbs"]),
            float(request.form["restecg"]),
            float(request.form["thalach"]),
            float(request.form["exang"]),
            float(request.form["oldpeak"]),
            float(request.form["slope"]),
            float(request.form["ca"]),
            float(request.form["thal"]),
        ]

        input_data = np.array([features])
        prediction = model.predict(input_data)[0]

        if prediction == 1:
            result = "⚠️ High Risk of Heart Disease"
            risk_class = "high-risk"
        else:
            result = "💚 Low Risk of Heart Disease"
            risk_class = "low-risk"

        return render_template("index.html", result=result, risk_class=risk_class)

    except Exception as e:
        return render_template(
            "index.html", result=f"❌ Error: {str(e)}", risk_class="error"
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
