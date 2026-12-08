
import asyncio
import json

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from websockets.asyncio.client import connect


SERVER_URL = "ws://127.0.0.1:8000/realtime/ws"

DEVICE_ID = 1
INPUT_RATE = 44100
TARGET_RATE = 16000
CHANNELS = 1
CHUNK_SECONDS = 1
TOTAL_CHUNKS = 4


async def main():

    print("Ouverture du microphone Realtek...")
    print("Parle pendant les 4 prochaines secondes.")

    async with connect(SERVER_URL, open_timeout=30) as websocket:

        response = json.loads(await websocket.recv())
        print("Connexion :", response)

        with sd.InputStream(
            device=DEVICE_ID,
            samplerate=INPUT_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=INPUT_RATE
        ) as microphone:

            for number in range(TOTAL_CHUNKS):

                print(f"\nEnregistrement : seconde {number + 1}/4")

                audio, overflowed = await asyncio.to_thread(
                    microphone.read,
                    INPUT_RATE
                )

                if overflowed:
                    print("Attention : débordement du microphone.")

                audio = audio.reshape(-1)

                audio_16k = resample_poly(
                    audio.astype(np.float32),
                    TARGET_RATE,
                    INPUT_RATE
                )

                audio_16k = np.clip(
                    audio_16k,
                    -32768,
                    32767
                ).astype("<i2")

                audio_bytes = audio_16k.tobytes()

                await websocket.send(
                    json.dumps({"type": "audio_chunk"})
                )

                print("Serveur :", await websocket.recv())

                await websocket.send(audio_bytes)

                result = json.loads(await websocket.recv())

                print("Résultat :", result)

    print("\nTest microphone terminé.")


if __name__ == "__main__":
    asyncio.run(main())
