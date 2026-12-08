
import json
import asyncio

from pathlib import Path

import cv2
import numpy as np

from scipy.io.wavfile import write as write_wav
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.vision.face_emotion import analyze_face

from app.services.audio.realtime_audio import (
    decode_audio_chunk,
    SAMPLE_RATE
)

from app.services.audio.audio_features import analyze_audio_signal
from app.services.audio.audio_emotion import predict_audio_emotion
from app.services.audio.audio_transcription import transcribe_audio_signal
from app.services.text.text_sentiment import analyze_text_sentiment
from app.services.fusion.multimodal_fusion import fuse_multimodal


router = APIRouter(
    prefix="/realtime",
    tags=["Real-Time Multimodal Analysis"]
)

WINDOW_SECONDS = 4
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
MIN_AUDIO_SAMPLES = int(0.1 * SAMPLE_RATE)
MIN_TRANSCRIPTION_SAMPLES = SAMPLE_RATE
MAX_FACE_HISTORY = 10

AUDIO_OUTPUT_PATH = Path(
    r"C:\Users\asus\Desktop\Voxia\backend\server_audio_window.wav"
)


# ==========================================
# DECODAGE IMAGE
# ==========================================

def decode_video_frame(image_bytes: bytes):

    if not image_bytes:
        raise ValueError("Image vide.")

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        raise ValueError("Image JPEG invalide ou illisible.")

    return frame


# ==========================================
# FUSION MULTIMODALE
# ==========================================

def create_multimodal_result(
    face_history,
    audio_result,
    text_result
):

    vision_result = {
        "frames": face_history
    }

    return fuse_multimodal(
        vision_result,
        audio_result,
        text_result
    )


# ==========================================
# CONSTRUCTION DU TEXTE FINAL
# ==========================================

async def build_final_text_result(transcription_parts):

    complete_text = " ".join(
        part.strip()
        for part in transcription_parts
        if part and part.strip()
    ).strip()

    if not complete_text:

        return {
            "text": "",
            "status": "unavailable",
            "message": "Aucune parole exploitable n'a été reconnue."
        }

    try:

        sentiment = await asyncio.to_thread(
            analyze_text_sentiment,
            complete_text
        )

        return {
            "text": complete_text,
            **sentiment,
            "status": "success"
        }

    except Exception as error:

        print(
            "Erreur analyse du sentiment final :",
            str(error)
        )

        return {
            "text": complete_text,
            "status": "success",
            "sentiment_error": str(error)
        }


# ==========================================
# TRAITEMENT D'UNE FENETRE AUDIO
# ==========================================

async def process_audio_window(
    websocket,
    audio_window,
    face_history
):

    audio_window = np.asarray(
        audio_window,
        dtype=np.float32
    )

    duration = len(audio_window) / SAMPLE_RATE

    if len(audio_window) < MIN_AUDIO_SAMPLES:

        return {}, {
            "text": "",
            "status": "unavailable"
        }

    print(
        f"Voxia : traitement audio de {duration:.2f} secondes."
    )

    # --------------------------------------
    # EXTRACTION DES FEATURES
    # --------------------------------------

    features = await asyncio.to_thread(
        analyze_audio_signal,
        audio_window
    )

    # --------------------------------------
    # PREDICTION SVM
    # --------------------------------------

    prediction = await asyncio.to_thread(
        predict_audio_emotion,
        features
    )

    await websocket.send_json({
        "status": "audio_analysis",
        "duration_seconds": round(duration, 2),
        "features_count": len(features) - 2,
        "audio_analysis": prediction
    })

    print(
        "Voxia : prédiction audio :",
        prediction.get("predicted_expression")
    )

    # --------------------------------------
    # SAUVEGARDE WAV
    # --------------------------------------

    pcm_audio = np.clip(
        audio_window * 32768,
        -32768,
        32767
    ).astype("<i2")

    await asyncio.to_thread(
        write_wav,
        str(AUDIO_OUTPUT_PATH),
        SAMPLE_RATE,
        pcm_audio
    )

    # --------------------------------------
    # TRANSCRIPTION WHISPER
    # --------------------------------------

    text_result = {
        "text": "",
        "status": "unavailable"
    }

    if len(audio_window) >= MIN_TRANSCRIPTION_SAMPLES:

        try:

            transcription = await asyncio.to_thread(
                transcribe_audio_signal,
                audio_window,
                SAMPLE_RATE
            )

            recognized_text = transcription.get(
                "text",
                ""
            ).strip()

            print(
                "Voxia : transcription :",
                recognized_text
            )

            if (
                transcription.get("status") == "success"
                and recognized_text
            ):

                text_result = {
                    **transcription,
                    "status": "success"
                }

            else:

                text_result = {
                    **transcription,
                    "text": recognized_text,
                    "status": "unavailable"
                }

        except Exception as error:

            print(
                "Erreur Whisper :",
                str(error)
            )

            text_result = {
                "text": "",
                "status": "unavailable",
                "error": str(error)
            }

    else:

        print(
            "Voxia : fragment trop court pour la transcription Whisper."
        )

    await websocket.send_json({
        "status": "text_analysis",
        "text_analysis": text_result
    })

    # --------------------------------------
    # FUSION MULTIMODALE
    # --------------------------------------

    if face_history:

        try:

            fusion_result = await asyncio.to_thread(
                create_multimodal_result,
                face_history,
                prediction,
                text_result
            )

            await websocket.send_json({
                "status": "multimodal_analysis",
                "fusion": fusion_result
            })

        except Exception as error:

            print(
                "Erreur fusion multimodale :",
                str(error)
            )

    return prediction, text_result


# ==========================================
# WEBSOCKET TEMPS REEL
# ==========================================

@router.websocket("/ws")
async def realtime_websocket(websocket: WebSocket):

    await websocket.accept()

    print("Voxia WebSocket : client connecté.")

    expected_stream_type = None

    audio_buffer = np.empty(
        0,
        dtype=np.float32
    )

    face_history = []

    audio_result = {}

    transcription_parts = []

    try:

        await websocket.send_json({
            "status": "connected",
            "message": "Voxia real-time connection established."
        })

        while True:

            message = await websocket.receive()

            # ==================================
            # DECONNEXION
            # ==================================

            if message.get("type") == "websocket.disconnect":

                print("Voxia WebSocket : déconnexion reçue.")

                break

            # ==================================
            # MESSAGE JSON
            # ==================================

            if message.get("text") is not None:

                try:

                    data = json.loads(
                        message["text"]
                    )

                except json.JSONDecodeError:

                    await websocket.send_json({
                        "status": "error",
                        "message": "Invalid JSON message."
                    })

                    continue

                stream_type = data.get("type")

                # ----------------------------------
                # FINALISATION DE LA SESSION
                # ----------------------------------

                if stream_type == "finalize":

                    if expected_stream_type is not None:

                        await websocket.send_json({
                            "status": "error",
                            "message": "Pending binary data must be sent before finalization."
                        })

                        continue

                    print(
                        "Voxia : finalisation de la session."
                    )

                    # Traiter le dernier fragment audio.
                    if len(audio_buffer) >= MIN_AUDIO_SAMPLES:

                        final_audio = audio_buffer.copy()

                        audio_buffer = np.empty(
                            0,
                            dtype=np.float32
                        )

                        try:

                            audio_result, final_window_text = (
                                await process_audio_window(
                                    websocket,
                                    final_audio,
                                    face_history
                                )
                            )

                            recognized_text = (
                                final_window_text.get("text", "").strip()
                            )

                            if recognized_text:

                                transcription_parts.append(
                                    recognized_text
                                )

                        except Exception as error:

                            print(
                                "Erreur traitement audio final :",
                                str(error)
                            )

                            await websocket.send_json({
                                "status": "audio_analysis_error",
                                "message": str(error)
                            })

                    else:

                        audio_buffer = np.empty(
                            0,
                            dtype=np.float32
                        )

                    # ----------------------------------
                    # TRANSCRIPTION COMPLETE
                    # ----------------------------------

                    final_text_result = await build_final_text_result(
                        transcription_parts
                    )

                    # ----------------------------------
                    # FUSION FINALE
                    # ----------------------------------

                    final_fusion = None

                    if face_history and audio_result:

                        try:

                            final_fusion = await asyncio.to_thread(
                                create_multimodal_result,
                                face_history,
                                audio_result,
                                final_text_result
                            )

                        except Exception as error:

                            print(
                                "Erreur fusion finale :",
                                str(error)
                            )

                    # ----------------------------------
                    # RESULTAT FINAL
                    # ----------------------------------

                    await websocket.send_json({

                        "status": "session_complete",

                        "face_frames_count": len(face_history),

                        "face_analysis": face_history,

                        "audio_analysis": audio_result,

                        "text_analysis": final_text_result,

                        "fusion": final_fusion,

                        "message": "Voxia analysis completed."

                    })

                    print(
                        "Voxia : analyse finale terminée."
                    )

                    break

                # ----------------------------------
                # TYPES DE FLUX ACCEPTES
                # ----------------------------------

                if stream_type not in [
                    "video_frame",
                    "audio_chunk"
                ]:

                    await websocket.send_json({
                        "status": "error",
                        "message": "Unknown stream type."
                    })

                    continue

                if expected_stream_type is not None:

                    await websocket.send_json({
                        "status": "error",
                        "message": "Previous stream data is still expected."
                    })

                    continue

                expected_stream_type = stream_type

                await websocket.send_json({
                    "status": "awaiting_data",
                    "stream_type": stream_type,
                    "message": "Send the binary data."
                })

            # ==================================
            # DONNEES BINAIRES
            # ==================================

            elif message.get("bytes") is not None:

                binary_data = message["bytes"]

                if not binary_data:

                    await websocket.send_json({
                        "status": "error",
                        "message": "Empty binary data."
                    })

                    expected_stream_type = None

                    continue

                if expected_stream_type is None:

                    await websocket.send_json({
                        "status": "error",
                        "message": "Send a stream type before binary data."
                    })

                    continue

                # ==================================
                # ANALYSE VIDEO
                # ==================================

                if expected_stream_type == "video_frame":

                    try:

                        frame = decode_video_frame(
                            binary_data
                        )

                        height, width = frame.shape[:2]

                        face_result = await asyncio.to_thread(
                            analyze_face,
                            frame
                        )

                        await websocket.send_json({
                            "status": "video_frame_analyzed",
                            "width": width,
                            "height": height,
                            "face_analysis": face_result
                        })

                        if face_result.get("status") == "success":

                            face_history.append({
                                "analysis": face_result
                            })

                            face_history[:] = face_history[
                                -MAX_FACE_HISTORY:
                            ]

                            if audio_result:

                                fusion_result = await asyncio.to_thread(
                                    create_multimodal_result,
                                    face_history,
                                    audio_result,
                                    {
                                        "text": " ".join(
                                            transcription_parts
                                        ),
                                        "status": "success"
                                        if transcription_parts
                                        else "unavailable"
                                    }
                                )

                                await websocket.send_json({
                                    "status": "multimodal_analysis",
                                    "fusion": fusion_result
                                })

                    except ValueError as error:

                        await websocket.send_json({
                            "status": "error",
                            "message": str(error)
                        })

                    except Exception as error:

                        print(
                            "Erreur analyse faciale :",
                            str(error)
                        )

                        await websocket.send_json({
                            "status": "face_analysis_error",
                            "message": str(error)
                        })

                # ==================================
                # ANALYSE AUDIO
                # ==================================

                elif expected_stream_type == "audio_chunk":

                    try:

                        audio_chunk = decode_audio_chunk(
                            binary_data
                        )

                        audio_buffer = np.concatenate([
                            audio_buffer,
                            audio_chunk
                        ])

                        analyzed_windows = 0

                        while len(audio_buffer) >= WINDOW_SAMPLES:

                            audio_window = audio_buffer[
                                :WINDOW_SAMPLES
                            ].copy()

                            audio_buffer = audio_buffer[
                                WINDOW_SAMPLES:
                            ].copy()

                            audio_result, window_text_result = (
                                await process_audio_window(
                                    websocket,
                                    audio_window,
                                    face_history
                                )
                            )

                            recognized_text = (
                                window_text_result.get("text", "").strip()
                            )

                            # Conserver les transcriptions précédentes.
                            if recognized_text:

                                transcription_parts.append(
                                    recognized_text
                                )

                            analyzed_windows += 1

                        if analyzed_windows == 0:

                            await websocket.send_json({
                                "status": "audio_chunk_received",
                                "bytes_received": len(binary_data),
                                "buffer_duration_seconds": round(
                                    len(audio_buffer) / SAMPLE_RATE,
                                    2
                                ),
                                "message": "Audio chunk received."
                            })

                    except ValueError as error:

                        await websocket.send_json({
                            "status": "error",
                            "message": str(error)
                        })

                    except Exception as error:

                        print(
                            "Erreur analyse audio :",
                            str(error)
                        )

                        await websocket.send_json({
                            "status": "audio_analysis_error",
                            "message": str(error)
                        })

                # Réinitialiser le type de flux.
                expected_stream_type = None

    except WebSocketDisconnect:

        print("Voxia WebSocket : client déconnecté.")

    except Exception as error:

        print(
            "Erreur WebSocket Voxia :",
            str(error)
        )

    finally:

        print("Voxia : fermeture de la connexion.")
