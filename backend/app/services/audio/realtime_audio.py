
import numpy as np
# Configuration audio
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # PCM int16 = 16 bits


def decode_audio_chunk(audio_bytes: bytes) -> np.ndarray:
    """
    Convertit un chunk audio PCM int16 en signal float32.
    Format attendu : 16 kHz, mono, signed 16-bit PCM.
    """

    if not audio_bytes:
        raise ValueError("Chunk audio vide.")

    if len(audio_bytes) % SAMPLE_WIDTH != 0:
        raise ValueError("Taille du chunk PCM invalide.")

    audio_int16 = np.frombuffer(
        audio_bytes,
        dtype="<i2"
    )

    audio_float32 = audio_int16.astype(
        np.float32
    ) / 32768.0

    return audio_float32


def validate_audio_signal(audio: np.ndarray) -> dict:
    """
    Vérifie la validité d'un signal audio.
    """

    if audio is None or len(audio) == 0:
        raise ValueError("Signal audio vide.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Le signal audio contient des valeurs invalides.")

    duration = len(audio) / SAMPLE_RATE

    if duration < 0.1:
        raise ValueError("Signal audio trop court.")

    peak = float(np.max(np.abs(audio)))

    if peak < 1e-6:
        raise ValueError("Aucun son détectable.")

    return {
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "duration_seconds": round(duration, 2),
        "samples": int(len(audio)),
        "peak_amplitude": round(peak, 4)
    }


def create_audio_window(
    audio_chunks: list[np.ndarray],
    window_seconds: float = 4.0
) -> dict | None:
    """
    Fusionne les chunks audio et extrait une fenêtre complète.
    Retourne la fenêtre et le signal restant.
    """

    if not audio_chunks:
        raise ValueError("Aucun chunk audio disponible.")

    audio = np.concatenate(audio_chunks)

    required_samples = int(
        SAMPLE_RATE * window_seconds
    )

    if len(audio) < required_samples:
        return None

    window = audio[:required_samples]

    remaining = audio[required_samples:]

    return {
        "audio": window,
        "remaining": remaining
    }
