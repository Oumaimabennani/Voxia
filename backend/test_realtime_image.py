
import asyncio
import json
import cv2
import websockets

from pathlib import Path


async def test_realtime_image():

    uri = "ws://127.0.0.1:8000/realtime/ws"

    image_path = Path("test_face.jpg")

    if not image_path.exists():
        print("Image introuvable :", image_path.resolve())
        return

    # Charger la vraie photo
    image = cv2.imread(str(image_path))

    if image is None:
        print("Impossible de lire la photo.")
        return

    height, width = image.shape[:2]

    print(f"Image chargée : {width} x {height}")

    # Encoder en JPEG
    success, encoded_image = cv2.imencode(".jpg", image)

    if not success:
        print("Impossible d'encoder l'image.")
        return

    image_bytes = encoded_image.tobytes()

    async with websockets.connect(uri) as websocket:

        response = await websocket.recv()
        print("\nConnexion :", json.loads(response))

        await websocket.send(json.dumps({
            "type": "video_frame"
        }))

        response = await websocket.recv()
        print("\nIdentification :", json.loads(response))

        await websocket.send(image_bytes)

        response = await websocket.recv()
        result = json.loads(response)

        print("\nAnalyse DeepFace :")
        print(json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ))


asyncio.run(test_realtime_image())
