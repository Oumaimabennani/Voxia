
import asyncio
import json
import websockets


async def test_streams():

    uri = "ws://127.0.0.1:8000/realtime/ws"

    async with websockets.connect(uri) as websocket:

        # 1. Connexion
        response = await websocket.recv()
        print("Connexion :", json.loads(response))

        # 2. Simuler une image JPEG
        await websocket.send(json.dumps({
            "type": "video_frame"
        }))

        response = await websocket.recv()
        print("\nRéponse vidéo :", json.loads(response))

        fake_image = b"\xff\xd8\xff\xe0" + b"\x00" * 100

        await websocket.send(fake_image)

        response = await websocket.recv()
        print("Données vidéo :", json.loads(response))

        # 3. Simuler un morceau audio PCM
        await websocket.send(json.dumps({
            "type": "audio_chunk"
        }))

        response = await websocket.recv()
        print("\nRéponse audio :", json.loads(response))

        fake_audio = b"\x00" * 32000

        await websocket.send(fake_audio)

        response = await websocket.recv()
        print("Données audio :", json.loads(response))


asyncio.run(test_streams())
