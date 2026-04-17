# 🎭 Text Emotion Detector

A machine learning web app that detects the emotional tone of any text — classifying it into **joy, sadness, anger, fear, surprise, or neutral**.

---

## Tech Stack

- **ML Model** — TF-IDF + Logistic Regression (scikit-learn)
- **Backend** — Flask (Python)
- **Frontend** — HTML, CSS
- **Data Augmentation** — Groq API (`llama-3.1-8b-instant`)

---

## Project Structure

```
emotion-detector/
├── app.py                                         # Flask server
├── requirements.txt                               # Dependencies
├── generate_data.py                               # Groq data augmentation
├── emotion_classification_lr_pipeline.pkl         # Trained model
└── templates/
    └── index.html                                 # Frontend
```

---

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server
python app.py
```

Visit `http://127.0.0.1:5000`

> Make sure `emotion_classification_lr_pipeline.pkl` is in the project root before running.

---

## Data Augmentation (Groq API)

1. Get a free API key at [console.groq.com](https://console.groq.com)
2. Add it to a `.env` file:
   ```
   GROQ_API_KEY=your_key_here
   ```
3. Run:
   ```bash
   python generate_data.py
   ```
4. Merge the output CSV in your notebook and retrain — see `retrain_snippet.py`

---

## API

**POST** `/predict`

```json
// Request
{ "text": "I can't believe I got the job!" }

// Response
{
  "prediction": "joy",
  "confidence": 91.23,
  "probabilities": { "joy": 91.23, "surprise": 5.1, ... }
}
```