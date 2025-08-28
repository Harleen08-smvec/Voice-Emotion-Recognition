# 🎙️ Voice Emotion Recognition — Starter (Streamlit)

This is a beginner-friendly starter kit for a Voice Emotion Recognition (VER) project.
In **Step 1–3**, you'll:
- set up a virtual environment,
- install dependencies,
- run a simple Streamlit app,
- test with built-in sample audios.

Later we'll replace the toy classifier with a real ML model trained on MFCCs/mel-spectrograms.

---

## ✅ Quick Start

### 1) Create a project folder & virtual environment
```bash
# Windows (PowerShell or Command Prompt)
cd path\to\your\projects
# Unzip this folder and cd into it:
cd voice_emotion_starter

# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scriptsctivate

# If you're on macOS/Linux:
# python3 -m venv .venv
# source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Verify Streamlit is installed
```bash
python -m streamlit hello
```
If the demo opens in your browser, you're good. Close it and continue.

### 4) Run the app
```bash
python -m streamlit run app.py
```

### 5) Test with sample audio
- Click **"Try sample: Happy 😀"** → Expect prediction **HAPPY** (toy baseline)
- Click **"Try sample: Sad 😔"** → Expect prediction **SAD** (toy baseline)

You can also upload a `.wav` file of your own voice (2–10 seconds).
The current classifier is **not accurate**; it's just to verify the pipeline.

---

## Project Structure
```text
voice_emotion_starter/
├── app.py
├── requirements.txt
├── README.md
├── samples/
│   ├── sample_happy.wav
│   └── sample_sad.wav
└── src/
    ├── classifier.py
    └── features.py
```

---

## Next Steps
- Add microphone recording
- Extract MFCCs and train a real model (SVM/CNN)
- Save/load the trained model (`.pkl` or `.pt`)
- Improve the UI with live predictions
