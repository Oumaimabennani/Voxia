
import asyncio
import json
import cv2
from websockets.asyncio.client import connect

SERVER_URL = "ws://127.0.0.1:8000/realtime/ws"
CAMERA_ID = 0
TOTAL_FRAMES = 4


async def main():
    camera = cv2.VideoCapture(CAMERA_ID)

    if not camera.isOpened():
        print("Impossible d'ouvrir la caméra.")
        return

    print("Camera ouverte.")

    try:
        async with connect(SERVER_URL, open_timeout=30) as websocket:
            response = json.loads(await websocket.recv())
            print("Connexion :", response)

            for number in range(TOTAL_FRAMES):
                print(f"\nCapture image {number + 1}/4")

                success, frame = camera.read()

                if not success:
                    print("Capture impossible.")
                    break

                cv2.imwrite("camera_debug.jpg", frame)
                print("Image sauvegardee : camera_debug.jpg")

                success, encoded = cv2.imencode(".jpg", frame)

                if not success:
                    print("Erreur encodage.")
                    continue

                await websocket.send(
                    json.dumps({"type": "video_frame"})
                )

                print("Serveur :", await websocket.recv())

                await websocket.send(encoded.tobytes())

                result = json.loads(await websocket.recv())
                print("Analyse :", result)

                await asyncio.sleep(1)

    finally:
        camera.release()

    print("\nTest termine.")


if __name__ == "__main__":
    asyncio.run(main())
