
import numpy as np

from app.services.audio.audio_features import analyze_audio_signal
from app.services.audio.audio_emotion import predict_audio_emotion


# Générer un signal audio de test de 4 secondes
sample_rate = 16000
duration = 4

time = np.linspace(
    0,
    duration,
    sample_rate * duration,
    endpoint=False
)

signal = (
    0.4 * np.sin(2 * np.pi * 220 * time)
).astype(np.float32)


# Extraire les caractéristiques
features = analyze_audio_signal(signal)

print("Nombre de caractéristiques :", len(features) - 2)
print("\nDurée :", features["duration_seconds"])
print("Fréquence :", features["sample_rate"])


# Prédiction SVM
result = predict_audio_emotion(features)

print("\nRésultat SVM :")
print(result)
