
import sounddevice as sd
import numpy as np
from scipy.signal import resample_poly

from app.services.audio.audio_transcription import (
    transcribe_audio_signal
)

MICROPHONE_ID = 1
INPUT_RATE = 44100
TARGET_RATE = 16000
DURATION = 6

print("Parle en français pendant 6 secondes...")

audio = sd.rec(
    int(DURATION * INPUT_RATE),
    samplerate=INPUT_RATE,
    channels=1,
    dtype="float32",
    device=MICROPHONE_ID
)

sd.wait()

audio = audio.reshape(-1)

audio_16k = resample_poly(
    audio,
    TARGET_RATE,
    INPUT_RATE
).astype(np.float32)

print("\nTranscription en cours...")

result = transcribe_audio_signal(
    audio_16k,
    TARGET_RATE
)

print("\nRésultat Whisper :")
print(result)
