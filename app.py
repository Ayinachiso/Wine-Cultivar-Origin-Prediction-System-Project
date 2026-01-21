# app.py
# Main Flask application for Wine Cultivar Origin Prediction
# (Rename and use this as your main entry point for deployment and GitHub)

from flask import Flask, render_template, request
import numpy as np
import joblib
import os

# Load model and scaler
MODEL_PATH = os.path.join('model', 'wine_cultivar_model.pkl')
SCALER_PATH = os.path.join('model', 'scaler.save')
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

app = Flask(__name__)

@app.route("/")
def home():
    """Render the main page with the input form."""
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """
    Receive input from the form, preprocess, predict wine cultivar origin, and render result.
    """
    try:
        # Get form data and convert to float
        features = [
            float(request.form["alcohol"]),
            float(request.form["malic_acid"]),
            float(request.form["ash"]),
            float(request.form["magnesium"]),
            float(request.form["color_intensity"]),
            float(request.form["proline"])
        ]
        input_features = np.array(features).reshape(1, -1)
        input_features = scaler.transform(input_features)
        prediction = model.predict(input_features)
        cultivator = int(prediction[0])
        cultivator_names = ["Cultivar 1", "Cultivar 2", "Cultivar 3"]
        result = f"Predicted Origin: {cultivator_names[cultivator]}"
    except Exception as e:
        result = f"Error: {str(e)}"
    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
