
import asyncio
import json

import numpy as np
import websockets


SAMPLE_RATE = 16000
DURATION = 4


async def main():

    # Générer un signal audio de 4 secondes
    time = np.linspace(
        0,
        DURATION,
        SAMPLE_RATE * DURATION,
        endpoint=False
    )

    signal = (
        0.4 * np.sin(2 * np.pi * 220 * time)
    )

    # Convertir en PCM int16 little-endian
    audio_int16 = (
        signal * 32767
    ).astype("<i2")

    audio_bytes = audio_int16.tobytes()

    print("Taille audio :", len(audio_bytes), "octets")

    async with websockets.connect(
    "ws://127.0.0.1:8000/realtime/ws",
    open_timeout=30
) as websocket:

        # Réponse de connexion
        response = json.loads(
            await websocket.recv()
        )

        print("\nConnexion :")
        print(response)

        # Envoyer le type de flux
        await websocket.send(
            json.dumps({
                "type": "audio_chunk"
            })
        )

        response = json.loads(
            await websocket.recv()
        )

        print("\nIdentification du flux :")
        print(response)

        # Envoyer les données audio
        await websocket.send(audio_bytes)

        response = json.loads(
            await websocket.recv()
        )

        print("\nAnalyse audio :")
        print(json.dumps(
            response,
            indent=4,
            ensure_ascii=False
        ))


asyncio.run(main())
