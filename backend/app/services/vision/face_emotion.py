
from pathlib import Path

import cv2
import numpy as np
from deepface import DeepFace


def analyze_face(image) -> dict:
    """
    Analyse les expressions faciales visibles.

    Accepte :
    - un chemin vers une image ;
    - une image OpenCV sous forme de tableau NumPy (BGR).

    Les scores sont des sorties du modèle et ne représentent
    pas des probabilités d'émotions réelles.
    """

    try:
        # Vérification et préparation de l'image
        if isinstance(image, (str, Path)):
            image_input = str(image)

            if not Path(image_input).is_file():
                raise ValueError("Le fichier image est introuvable.")

        elif isinstance(image, np.ndarray):
            if image.size == 0:
                raise ValueError("Image vide.")

            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(
                    "L'image doit avoir 3 canaux de couleur (BGR)."
                )

            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)

            image_input = image

        else:
            raise TypeError(
                "Format invalide : fournir un chemin ou une image NumPy."
            )

        # Analyse DeepFace
        results = DeepFace.analyze(
            img_path=image_input,
            actions=["emotion"],
            detector_backend="opencv",
            enforce_detection=True,
            silent=True
        )

        if not results:
            raise ValueError("Aucun visage détecté.")

        # Premier visage détecté
        result = results[0]

        emotion_scores = result.get("emotion", {})

        if not emotion_scores:
            raise ValueError(
                "Impossible d'obtenir les scores d'expression."
            )

        ranking = sorted(
            emotion_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return {
            "status": "success",
            "predicted_expression": str(
                result.get("dominant_emotion", "unknown")
            ),
            "model": "DeepFace",
            "scores": {
                str(label): round(float(score), 2)
                for label, score in emotion_scores.items()
            },
            "top_3_expressions": [
                {
                    "expression": str(label),
                    "score": round(float(score), 2)
                }
                for label, score in ranking[:3]
            ],
            "face_region": result.get("region")
        }

    except (ValueError, TypeError):
        raise

    except Exception as error:
        raise RuntimeError(
            f"Erreur lors de l'analyse faciale : {error}"
        ) from error
