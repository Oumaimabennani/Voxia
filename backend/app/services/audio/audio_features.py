
from pathlib import Path

import librosa
import numpy as np

SAMPLE_RATE = 16000


def extract_features(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:

    signal = np.asarray(signal, dtype=np.float32)

    if len(signal) < 1600:
        raise ValueError("Audio trop court (minimum 0.1 seconde).")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal audio invalide.")

    if np.max(np.abs(signal)) < 1e-6:
        raise ValueError("Aucun son détectable.")

    if sample_rate != SAMPLE_RATE:
        signal = librosa.resample(
            signal,
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE
        )
        sample_rate = SAMPLE_RATE

    mfcc = librosa.feature.mfcc(
        y=signal, sr=sample_rate, n_mfcc=13
    )

    rms = librosa.feature.rms(y=signal)[0]
    zcr = librosa.feature.zero_crossing_rate(y=signal)[0]

    centroid = librosa.feature.spectral_centroid(
        y=signal, sr=sample_rate
    )[0]

    bandwidth = librosa.feature.spectral_bandwidth(
        y=signal, sr=sample_rate
    )[0]

    pitch = librosa.yin(
        signal, fmin=65, fmax=400, sr=sample_rate
    )

    features = {}

    for i in range(13):
        features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfcc[i]))
        features[f"mfcc_{i + 1}_std"] = float(np.std(mfcc[i]))

    for name, values in [
        ("rms", rms),
        ("zcr", zcr),
        ("centroid", centroid),
        ("bandwidth", bandwidth),
        ("pitch", pitch)
    ]:
        features[f"{name}_mean"] = float(np.mean(values))
        features[f"{name}_std"] = float(np.std(values))

    return {
        "duration_seconds": round(len(signal) / sample_rate, 2),
        "sample_rate": sample_rate,
        **{
            key: round(value, 6)
            for key, value in features.items()
        }
    }


def analyze_audio_signal(signal: np.ndarray) -> dict:
    return extract_features(signal, SAMPLE_RATE)


def analyze_audio_file(audio_path: str) -> dict:

    path = Path(audio_path)

    if not path.exists():
        raise FileNotFoundError(f"Audio introuvable : {path}")

    signal, sample_rate = librosa.load(
        path, sr=SAMPLE_RATE, mono=True
    )

    return extract_features(signal, sample_rate)
