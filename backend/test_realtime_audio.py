
import numpy as np

from app.services.audio.realtime_audio import (
    decode_audio_chunk,
    validate_audio_signal,
    create_audio_window
)


# 1. Générer un signal audio de test
sample_rate = 16000
duration = 5

time = np.linspace(
    0,
    duration,
    sample_rate * duration,
    endpoint=False
)

signal = 0.5 * np.sin(
    2 * np.pi * 440 * time
)

# 2. Convertir en PCM int16
audio_int16 = (
    signal * 32767
).astype("<i2")

audio_bytes = audio_int16.tobytes()

# 3. Simuler plusieurs chunks reçus
chunks = []

chunk_size = 16000 * 2  # 1 seconde en octets

for start in range(0, len(audio_bytes), chunk_size):

    chunk_bytes = audio_bytes[
        start:start + chunk_size
    ]

    decoded_chunk = decode_audio_chunk(
        chunk_bytes
    )

    chunks.append(decoded_chunk)

print("Nombre de chunks :", len(chunks))

# 4. Fusionner et valider le signal
full_audio = np.concatenate(chunks)

information = validate_audio_signal(
    full_audio
)

print("\nInformations audio :")
print(information)

# 5. Extraire une fenêtre de 4 secondes
result = create_audio_window(
    chunks,
    window_seconds=4.0
)

print("\nFenêtre audio :")
print("Durée :", len(result["audio"]) / sample_rate)
print("Échantillons restants :", len(result["remaining"]))
