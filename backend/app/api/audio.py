
import os
import tempfile

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.services.audio.audio_features import analyze_audio_file
from app.services.audio.audio_emotion import predict_audio_emotion
from app.services.audio.audio_transcription import transcribe_audio

from app.services.text.text_sentiment import analyze_text_sentiment

from app.services.fusion.fusion_service import fuse_audio_text


router = APIRouter(
    prefix="/audio",
    tags=["Audio Analysis"]
)


@router.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):

    allowed_types = [
        "audio/wav",
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp4",
        "audio/webm",
        "audio/ogg"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format."
        )

    temp_path = None

    try:
        # 1. Lire le fichier audio
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Empty audio file."
            )

        # 2. Créer un fichier temporaire
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".audio"
        ) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name

        # 3. Extraire les caractéristiques acoustiques
        features = analyze_audio_file(temp_path)

        # 4. Prédire l'expression vocale avec le SVM
        audio_emotion = predict_audio_emotion(features)

        # 5. Transcrire la voix avec Whisper
        transcription = transcribe_audio(temp_path)

        # 6. Analyser la polarité du texte avec CamemBERT
        sentiment = analyze_text_sentiment(
            transcription["text"]
        )

        # 7. Fusionner les résultats audio et texte
        fusion = fuse_audio_text(
            audio_emotion,
            sentiment
        )

        # 8. Retourner tous les résultats
        return {
            "status": "success",
            "message": "Audio analyzed successfully",
            "features": features,
            "audio_emotion": audio_emotion,
            "transcription": transcription,
            "sentiment": sentiment,
            "fusion": fusion
        }

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        print(f"Audio analysis error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Audio analysis failed."
        )

    finally:
        # 9. Supprimer le fichier temporaire
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
