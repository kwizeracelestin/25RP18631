from flask import Flask, request, render_template
import pickle
import numpy as np

# Load trained model
with open("25RP18631.sav", "rb") as file:
    model = pickle.load(file)

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    volume = float(request.form["volume"])
    weight = float(request.form["weight"])

    prediction = model.predict([[volume, weight]])
    output = round(prediction[0], 2)

    return render_template(
        "index.html",
        prediction_text=f"Predicted CO₂ Emission: {output}"
    )

if __name__ == "__main__":
    app.run(debug=True)
