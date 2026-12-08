
import asyncio
import websockets


async def main():

    print("Tentative de connexion...")

    try:
        async with websockets.connect(
            "ws://127.0.0.1:8000/realtime/ws",
            open_timeout=30
        ) as websocket:

            print("Connexion WebSocket réussie !")

            response = await websocket.recv()

            print("Réponse du serveur :")
            print(response)

    except Exception as error:

        print("Erreur :", repr(error))


asyncio.run(main())
