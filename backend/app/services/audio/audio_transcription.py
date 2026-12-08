
import numpy as np
from faster_whisper import WhisperModel


# Configuration du modèle
MODEL_SIZE = "small"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

SAMPLE_RATE = 16000


# Chargement du modèle
model = WhisperModel(
    MODEL_SIZE,
    device=DEVICE,
    compute_type=COMPUTE_TYPE
)


def transcribe_audio_signal(
    audio_signal: np.ndarray,
    sample_rate: int = SAMPLE_RATE
) -> dict:
    """
    Transcrit un signal audio directement en mémoire.
    """

    if audio_signal is None or len(audio_signal) < sample_rate:
        return {
            "text": "",
            "language": "fr",
            "language_probability": 0.0,
            "status": "insufficient_audio"
        }

    audio_signal = np.asarray(
        audio_signal,
        dtype=np.float32
    )

    if not np.all(np.isfinite(audio_signal)):
        raise ValueError("Signal audio invalide.")

    # Normalisation si le signal est encore en PCM int16
    if np.max(np.abs(audio_signal)) > 1.0:
        audio_signal = audio_signal / 32768.0

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Le signal doit être échantillonné à {SAMPLE_RATE} Hz."
        )

    segments, info = model.transcribe(
        audio_signal,
        language="fr",
        task="transcribe",
        beam_size=5,
        temperature=0.2,
        vad_filter=False,
        no_speech_threshold=0.3,
        condition_on_previous_text=False
    )

    transcription = " ".join(
        segment.text.strip()
        for segment in segments
    ).strip()

    return {
        "text": transcription,
        "language": info.language,
        "language_probability": round(
            info.language_probability, 4
        ),
        "status": "success" if transcription else "empty"
    }


def transcribe_audio(audio_path: str) -> dict:
    """
    Transcrit un fichier audio en français.
    """

    segments, info = model.transcribe(
        audio_path,
        language="fr",
        task="transcribe",
        beam_size=5,
        temperature=0.2,
        vad_filter=False,
        no_speech_threshold=0.3,
        condition_on_previous_text=False
    )

    transcription = " ".join(
        segment.text.strip()
        for segment in segments
    ).strip()

    return {
        "text": transcription,
        "language": info.language,
        "language_probability": round(
            info.language_probability, 4
        ),
        "status": "success" if transcription else "empty"
    }
