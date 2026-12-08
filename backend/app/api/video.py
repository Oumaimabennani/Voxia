
import os
import tempfile
import subprocess

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.services.vision.video_analysis import analyze_video_faces

from app.services.audio.audio_features import analyze_audio_file
from app.services.audio.audio_emotion import predict_audio_emotion
from app.services.audio.audio_transcription import transcribe_audio

from app.services.text.text_sentiment import analyze_text_sentiment

from app.services.fusion.fusion_service import fuse_audio_text
from app.services.fusion.multimodal_fusion import fuse_multimodal


router = APIRouter(
    prefix="/video",
    tags=["Video Analysis"]
)


@router.post("/analyze")
async def analyze_video(file: UploadFile = File(...)):

    allowed_types = [
        "video/mp4",
        "video/webm",
        "video/quicktime",
        "video/x-msvideo",
        "video/x-matroska"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    video_path = None
    audio_path = None

    try:
        # 1. Lecture de la vidéo
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Empty video file."
            )

        suffix = os.path.splitext(
            file.filename or "video.mp4"
        )[1] or ".mp4"

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_video:
            temp_video.write(content)
            video_path = temp_video.name

        # 2. Analyse des expressions faciales
        vision_result = analyze_video_faces(
            video_path,
            interval_seconds=1.0
        )

        # 3. Extraction de la piste audio avec FFmpeg
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav"
        ) as temp_audio:
            audio_path = temp_audio.name

        extraction = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", video_path,
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                audio_path
            ],
            capture_output=True,
            text=True,
            timeout=120
        )

        # 4. Gestion d'une vidéo sans piste audio
        if extraction.returncode != 0:
            return {
                "status": "partial_success",
                "message": "Video analyzed, but audio extraction failed.",
                "vision": vision_result,
                "audio": {
                    "status": "unavailable",
                    "reason": "No audio track or unsupported audio stream."
                },
                "multimodal_fusion": {
                    "status": "unavailable",
                    "reason": "Audio modality is unavailable."
                }
            }

        # 5. Extraction des caractéristiques acoustiques
        features = analyze_audio_file(audio_path)

        # 6. Prédiction de l'expression vocale avec SVM
        audio_emotion = predict_audio_emotion(features)

        # 7. Transcription de la voix avec Whisper
        transcription = transcribe_audio(audio_path)

        transcript_text = transcription.get(
            "text", ""
        ).strip()

        # 8. Analyse du sentiment textuel
        if transcript_text:

            text_sentiment = analyze_text_sentiment(
                transcript_text
            )

            # Fusion audio + texte
            audio_text_fusion = fuse_audio_text(
                audio_emotion,
                text_sentiment
            )

        else:

            text_sentiment = {
                "status": "unavailable",
                "reason": "No speech detected."
            }

            audio_text_fusion = None

        # 9. Fusion des trois modalités
        multimodal_fusion = fuse_multimodal(
            vision_result,
            audio_emotion,
            text_sentiment
        )

        # 10. Résultat final
        return {
            "status": "success",
            "message": "Video multimodal analysis completed.",

            "vision": vision_result,

            "audio": {
                "features": features,
                "expression": audio_emotion
            },

            "transcription": transcription,

            "text_sentiment": text_sentiment,

            "audio_text_fusion": audio_text_fusion,

            "multimodal_fusion": multimodal_fusion,

            "fusion_note": (
                "Multimodal fusion uses rule-based majority voting. "
                "It is not a trained multimodal model. "
                "The output describes model-estimated expressions "
                "and textual polarity, not internal emotional states."
            )
        }

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=408,
            detail="Video audio extraction timed out."
        )

    except Exception as error:
        print(f"Video analysis error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Video analysis failed."
        )

    finally:

        for path in [video_path, audio_path]:

            if path and os.path.exists(path):
                os.remove(path)
