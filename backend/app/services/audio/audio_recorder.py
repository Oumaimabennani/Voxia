
import sounddevice as sd
import soundfile as sf
import numpy as np
from pathlib import Path

SAMPLE_RATE = 16000
MICROPHONE_ID = 1


def get_next_filename():
    number = 1

    while Path(f"real_voice{number}.wav").exists():
        number += 1

    return f"real_voice{number}.wav"


def record_voice():

    audio_chunks = []

    def audio_callback(indata, frames, time, status):
        if status:
            print(status)

        audio_chunks.append(indata.copy())

    print("\nPrépare-toi à parler.")
    input("Appuie sur ENTRÉE pour commencer l'enregistrement...")

    print("\nENREGISTREMENT EN COURS...")
    print("Parle normalement.")
    print("Appuie sur ENTRÉE lorsque tu as terminé.\n")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=MICROPHONE_ID,
            callback=audio_callback
        ):
            input()

    except KeyboardInterrupt:
        print("\nEnregistrement interrompu.")

    if not audio_chunks:
        print("Aucun audio enregistré.")
        return None

    audio = np.concatenate(audio_chunks, axis=0)

    output_path = get_next_filename()

    sf.write(output_path, audio, SAMPLE_RATE)

    duration = len(audio) / SAMPLE_RATE

    print(f"\nEnregistrement terminé : {output_path}")
    print(f"Durée : {duration:.2f} secondes")

    return output_path


if __name__ == "__main__":
    record_voice()
