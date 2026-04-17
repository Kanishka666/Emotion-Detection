# ── app.py ──────────────────────────────────────────────────────────────────
# Flask server — serves the frontend HTML and handles the /predict API route.
# ─────────────────────────────────────────────────────────────────────────────

from flask import Flask, request, jsonify, render_template
# render_template → tells Flask to serve an HTML file from the /templates folder
import joblib
import neattext.functions as nfx
import numpy as np

# ── 1. Create the Flask app ──────────────────────────────────────────────────
app = Flask(__name__)

# ── 2. Load the trained model once at startup ────────────────────────────────
MODEL_PATH = "emotion_classification_lr_pipeline.pkl"

try:
    model = joblib.load(MODEL_PATH)
    print(f" Model loaded successfully from '{MODEL_PATH}'")
except FileNotFoundError:
    model = None
    print(f"ERROR: Model file '{MODEL_PATH}' not found. Place it in the same folder as app.py.")


# ── 3. Text cleaning (must match training pipeline exactly) ──────────────────
def clean_text(text: str) -> str:
    text = nfx.remove_stopwords(text)
    text = nfx.remove_userhandles(text)
    text = nfx.remove_punctuations(text)
    return text


# ── 4. Route: serve the frontend ─────────────────────────────────────────────
# GET /  →  Flask looks inside /templates/ and serves index.html
@app.route("/")
def index():
    return render_template("index.html")


# ── 5. Route: health check ────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ready" if model else "model_not_loaded"})


# ── 6. Route: prediction API ──────────────────────────────────────────────────
# POST /predict  →  receives { "text": "..." }, returns emotion + probabilities
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model is not loaded. Check server logs."}), 500

    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Request body must contain a 'text' field."}), 400

    user_text = data["text"].strip()
    if not user_text:
        return jsonify({"error": "Text cannot be empty."}), 400

    cleaned      = clean_text(user_text)
    prediction   = model.predict([cleaned])[0]
    prob_array   = model.predict_proba([cleaned])[0]
    class_names  = model.classes_

    probabilities = {
        emotion: round(float(prob) * 100, 2)
        for emotion, prob in zip(class_names, prob_array)
    }
    confidence = round(float(np.max(prob_array)) * 100, 2)

    return jsonify({
        "input_text":    user_text,
        "prediction":    prediction,
        "confidence":    confidence,
        "probabilities": probabilities
    })


# ── 7. Run the server ─────────────────────────────────────────────────────────
# Visit http://127.0.0.1:5000 in your browser after running:  python app.py
if __name__ == "__main__":
    app.run(debug=True, port=5000)
