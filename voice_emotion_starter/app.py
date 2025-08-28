import os
import io
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import librosa.display

from src.features import load_audio_from_path, load_audio_from_bytes, extract_features, mel_spectrogram_db
from src.classifier import predict_emotion

st.set_page_config(page_title="Voice Emotion Recognition - Starter", page_icon="🎙️", layout="centered")
st.title("🎙️ Voice Emotion Recognition (Starter)")
st.write(
    "Upload a WAV audio clip (2–10 seconds of speech) or try the built-in samples. "
    "We will extract basic features and run a toy rule-based classifier to verify the pipeline. "
    "In later steps, we will replace this with a real ML model."
    "THANK HARLEEN THE GREAT LATER"
)

def process_and_display(file_bytes: bytes, label: str = "Uploaded"):
    try:
        y, sr = load_audio_from_bytes(file_bytes, sr=16000)
    except Exception as e:
        st.error(f"Could not read audio: {e}")
        return

    feats = extract_features(y, sr)
    pred = predict_emotion(feats)

    st.subheader(f"🔊 {label} Audio")
    st.audio(file_bytes, format="audio/wav")

    st.subheader("🧠 Predicted Emotion (toy baseline)")
    st.write(f"**{pred.upper()}**")

    st.subheader("📊 Mel Spectrogram")
    S_db = mel_spectrogram_db(y, sr)
    fig, ax = plt.subplots()
    img = librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel', ax=ax)
    ax.set_title('Mel Spectrogram (dB)')
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    st.pyplot(fig, clear_figure=True)

    st.subheader("📦 Feature Snapshot")
    st.json({"rmse": float(feats["rmse"]), "spectral_centroid_mean": float(feats["centroid"])})

st.header("1) Upload an audio file")
uploaded_file = st.file_uploader("Choose an audio file (.wav recommended)", type=["wav", "ogg", "flac", "mp3", "m4a"])

if uploaded_file is not None:
    file_bytes = uploaded_file.read()
    process_and_display(file_bytes, label="Uploaded")

st.header("2) Or try sample audios")
samples_dir = os.path.join(os.path.dirname(__file__), "samples")

col1, col2 = st.columns(2)
with col1:
    if st.button("Try sample: Happy 😀"):
        path = os.path.join(samples_dir, "sample_happy.wav")
        with open(path, "rb") as f:
            process_and_display(f.read(), label="Sample: Happy")
with col2:
    if st.button("Try sample: Sad 😔"):
        path = os.path.join(samples_dir, "sample_sad.wav")
        with open(path, "rb") as f:
            process_and_display(f.read(), label="Sample: Sad")

st.info("If `streamlit` command doesn't work in your terminal, try `python -m streamlit run app.py`.")
