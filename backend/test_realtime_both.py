
import asyncio
import json

import cv2
import numpy as np
import sounddevice as sd

from scipy.signal import resample_poly
from scipy.io.wavfile import write as write_wav
from websockets.asyncio.client import connect


SERVER_URL = "ws://127.0.0.1:8000/realtime/ws"

CAMERA_ID = 0
MICROPHONE_ID = 1

INPUT_RATE = 44100
TARGET_RATE = 16000

TOTAL_SECONDS = 4

WAV_OUTPUT = "microphone_live.wav"


# ============================================================
# CAPTURE MICROPHONE + SAUVEGARDE WAV
# ============================================================

async def capture_microphone(queue):

    print("Microphone : demarrage...")

    recorded_chunks = []

    with sd.InputStream(
        device=MICROPHONE_ID,
        samplerate=INPUT_RATE,
        channels=1,
        dtype="float32",
        blocksize=INPUT_RATE
    ) as microphone:

        for i in range(TOTAL_SECONDS):

            audio, overflowed = await asyncio.to_thread(
                microphone.read,
                INPUT_RATE
            )

            if overflowed:
                print("Attention : overflow microphone.")

            # Signal audio float32
            audio = audio.reshape(-1).astype(np.float32)

            # Vérifier le niveau sonore
            rms = np.sqrt(np.mean(audio ** 2))
            peak = np.max(np.abs(audio))

            print(
                f"Microphone seconde {i + 1}: "
                f"RMS={rms:.6f} | Peak={peak:.6f}"
            )

            # Conversion 44100 Hz vers 16000 Hz
            audio_16k = resample_poly(
                audio,
                TARGET_RATE,
                INPUT_RATE
            )

            # Conversion float32 vers int16
            audio_16k = np.clip(
                audio_16k,
                -1.0,
                1.0
            )

            audio_16k = (
                audio_16k * 32767
            ).astype("<i2")

            # Sauvegarder le chunk
            recorded_chunks.append(audio_16k.copy())

            # Envoyer au serveur
            await queue.put(
                ("audio_chunk", audio_16k.tobytes())
            )

            print(
                f"Microphone : seconde {i + 1}/{TOTAL_SECONDS} capturee."
            )

    # Fusionner les chunks
    complete_audio = np.concatenate(recorded_chunks)

    # Sauvegarder le WAV
    write_wav(
        WAV_OUTPUT,
        TARGET_RATE,
        complete_audio
    )

    print(f"Fichier WAV sauvegarde : {WAV_OUTPUT}")
    print("Capture microphone terminee.")


# ============================================================
# CAPTURE CAMERA + SAUVEGARDE DES IMAGES
# ============================================================

async def capture_camera(queue):

    print("Camera : demarrage...")

    camera = cv2.VideoCapture(CAMERA_ID)

    if not camera.isOpened():
        raise RuntimeError("Impossible d'ouvrir la camera.")

    try:

        for i in range(TOTAL_SECONDS):

            success, frame = await asyncio.to_thread(
                camera.read
            )

            if not success:
                print("Erreur de capture camera.")
                continue

            # Sauvegarder chaque image pour diagnostic
            debug_path = f"camera_debug_{i + 1}.jpg"

            saved = await asyncio.to_thread(
                cv2.imwrite,
                debug_path,
                frame
            )

            if saved:
                print(
                    f"Image debug sauvegardee : {debug_path}"
                )
            else:
                print(
                    f"Erreur sauvegarde : {debug_path}"
                )

            # Encodage JPEG
            success, encoded = cv2.imencode(
                ".jpg",
                frame
            )

            if not success:
                print("Erreur encodage image.")
                continue

            # Envoi au serveur
            await queue.put(
                ("video_frame", encoded.tobytes())
            )

            print(
                f"Camera : image {i + 1}/{TOTAL_SECONDS} capturee."
            )

            await asyncio.sleep(1)

    finally:

        camera.release()

    print("Capture camera terminee.")


# ============================================================
# RECEPTION DES REPONSES DU SERVEUR
# ============================================================

async def receive_responses(websocket, response_queue):

    try:

        while True:

            response = await websocket.recv()

            try:
                data = json.loads(response)

            except (json.JSONDecodeError, TypeError):

                data = {
                    "status": "invalid_response",
                    "message": str(response)
                }

            await response_queue.put(data)

    except asyncio.CancelledError:
        raise


# ============================================================
# AFFICHAGE DES RESULTATS
# ============================================================

def print_response(title, response):

    print(f"\n{title}")

    print(
        json.dumps(
            response,
            indent=2,
            ensure_ascii=False
        )
    )


# ============================================================
# ATTENTE D'UNE REPONSE SPECIFIQUE
# ============================================================

async def wait_for_status(response_queue, expected_status):

    while True:

        response = await asyncio.wait_for(
            response_queue.get(),
            timeout=120
        )

        status = response.get("status")

        if status == expected_status:
            return response

        if status in [
            "error",
            "face_analysis_error",
            "audio_analysis_error"
        ]:

            print_response(
                "ERREUR SERVEUR :",
                response
            )

            return response

        print_response(
            "Message serveur supplementaire :",
            response
        )


# ============================================================
# ENVOI DES FLUX AUDIO ET VIDEO
# ============================================================

async def send_streams(
    websocket,
    queue,
    response_queue
):

    audio_seen = False
    face_seen = False

    while True:

        item = await queue.get()

        if item is None:
            queue.task_done()
            break

        stream_type, binary_data = item

        try:

            # Annoncer le type de flux
            await websocket.send(
                json.dumps({
                    "type": stream_type
                })
            )

            acknowledgment = await wait_for_status(
                response_queue,
                "awaiting_data"
            )

            print_response(
                "Accuse de reception :",
                acknowledgment
            )

            if acknowledgment.get("status") != "awaiting_data":
                continue

            # Envoyer les donnees binaires
            await websocket.send(binary_data)

            # ========================================
            # ANALYSE AUDIO
            # ========================================

            if stream_type == "audio_chunk":

                response = await asyncio.wait_for(
                    response_queue.get(),
                    timeout=120
                )

                status = response.get("status")

                if status == "audio_chunk_received":

                    print_response(
                        "CHUNK AUDIO RECU :",
                        response
                    )

                    continue

                if status == "audio_analysis":

                    audio_seen = True

                    print_response(
                        "ANALYSE AUDIO SVM :",
                        response
                    )

                    # Analyse textuelle
                    text_response = await wait_for_status(
                        response_queue,
                        "text_analysis"
                    )

                    if text_response.get("status") == "text_analysis":

                        print_response(
                            "ANALYSE TEXTUELLE WHISPER + DISTILCAMEMBERT :",
                            text_response
                        )

                    else:

                        print_response(
                            "ANALYSE TEXTUELLE INDISPONIBLE :",
                            text_response
                        )

                    # Fusion multimodale
                    if face_seen:

                        fusion_response = await wait_for_status(
                            response_queue,
                            "multimodal_analysis"
                        )

                        if fusion_response.get("status") == "multimodal_analysis":

                            print_response(
                                "FUSION MULTIMODALE :",
                                fusion_response
                            )

                else:

                    print_response(
                        "REPONSE AUDIO INATTENDUE :",
                        response
                    )

            # ========================================
            # ANALYSE VIDEO
            # ========================================

            elif stream_type == "video_frame":

                response = await wait_for_status(
                    response_queue,
                    "video_frame_analyzed"
                )

                if response.get("status") != "video_frame_analyzed":

                    print_response(
                        "ANALYSE VISUELLE NON DISPONIBLE :",
                        response
                    )

                    continue

                print_response(
                    "ANALYSE VISUELLE DEEPFACE :",
                    response
                )

                face_analysis = response.get(
                    "face_analysis",
                    {}
                )

                if face_analysis.get("status") == "success":

                    face_seen = True

                    if audio_seen:

                        fusion_response = await wait_for_status(
                            response_queue,
                            "multimodal_analysis"
                        )

                        if fusion_response.get("status") == "multimodal_analysis":

                            print_response(
                                "FUSION MULTIMODALE :",
                                fusion_response
                            )

        except asyncio.TimeoutError:

            print(
                "\nERREUR : delai d'attente depasse pour le serveur."
            )

        finally:

            queue.task_done()


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

async def main():

    print("Demarrage de Voxia multimodal...")

    queue = asyncio.Queue()
    response_queue = asyncio.Queue()

    async with connect(
        SERVER_URL,
        open_timeout=30
    ) as websocket:

        # Connexion WebSocket
        response = json.loads(
            await websocket.recv()
        )

        print("Connexion :", response)

        # Demarrer le recepteur
        receiver = asyncio.create_task(
            receive_responses(
                websocket,
                response_queue
            )
        )

        # Demarrer l'expediteur
        sender = asyncio.create_task(
            send_streams(
                websocket,
                queue,
                response_queue
            )
        )

        try:

            # Capture simultanee microphone + camera
            await asyncio.gather(
                capture_microphone(queue),
                capture_camera(queue)
            )

            # Attendre le traitement de tous les flux
            await queue.join()

            # Arreter l'expediteur
            await queue.put(None)

            await sender

        finally:

            receiver.cancel()

            await asyncio.gather(
                receiver,
                return_exceptions=True
            )

    print("\nTest multimodal termine.")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    asyncio.run(main())
