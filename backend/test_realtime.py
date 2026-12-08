
import asyncio
import websockets
import json


async def test_realtime():

    uri = "ws://127.0.0.1:8000/realtime/ws"

    print("Connexion à Voxia...")

    async with websockets.connect(uri) as websocket:

        # 1. Réception du message de bienvenue
        response = await websocket.recv()
        print("\nRéponse du serveur :")
        print(json.loads(response))

        # 2. Envoi d'un message de test
        message = "Bonjour Voxia !"

        await websocket.send(message)

        print("\nMessage envoyé :", message)

        # 3. Réception de la réponse
        response = await websocket.recv()

        print("\nRéponse de Voxia :")
        print(json.loads(response))


asyncio.run(test_realtime())
