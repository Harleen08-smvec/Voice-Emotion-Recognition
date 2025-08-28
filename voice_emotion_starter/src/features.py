import numpy as np
import librosa

def load_audio_from_path(path, sr=16000):
    y, sr = librosa.load(path, sr=sr, mono=True)
    return y, sr

def load_audio_from_bytes(file_bytes, sr=16000):
    import io
    y, sr = librosa.load(io.BytesIO(file_bytes), sr=sr, mono=True)
    return y, sr

def extract_features(y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    rmse = librosa.feature.rms(y=y).mean()
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    return {
        "mfcc": mfcc,
        "rmse": float(rmse),
        "centroid": float(centroid),
    }

def mel_spectrogram_db(y, sr):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db
