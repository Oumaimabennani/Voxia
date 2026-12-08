
import asyncio
import json

import numpy as np
import websockets


SAMPLE_RATE = 16000
CHUNK_SECONDS = 1
TOTAL_CHUNKS = 4


async def main():

    time = np.linspace(
        0,
        CHUNK_SECONDS * TOTAL_CHUNKS,
        SAMPLE_RATE * CHUNK_SECONDS * TOTAL_CHUNKS,
        endpoint=False
    )

    signal = 0.4 * np.sin(2 * np.pi * 220 * time)

    audio = (
        signal * 32767
    ).astype("<i2")

    async with websockets.connect(
        "ws://127.0.0.1:8000/realtime/ws",
        open_timeout=30
    ) as websocket:

        print("Connexion :", json.loads(await websocket.recv()))

        for i in range(TOTAL_CHUNKS):

            start = i * SAMPLE_RATE
            end = (i + 1) * SAMPLE_RATE

            chunk = audio[start:end].tobytes()

            await websocket.send(json.dumps({
                "type": "audio_chunk"
            }))

            control = json.loads(await websocket.recv())

            await websocket.send(chunk)

            response = json.loads(await websocket.recv())

            print(f"\nChunk {i + 1} :")
            print("Contrôle :", control)
            print("Réponse :", json.dumps(
                response,
                ensure_ascii=False,
                indent=2
            ))


asyncio.run(main())
