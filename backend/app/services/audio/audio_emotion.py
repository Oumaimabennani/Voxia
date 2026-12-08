
from pathlib import Path

import joblib
import pandas as pd


# Chemin vers le modèle SVM
ROOT_DIR = Path(__file__).resolve().parents[4]
MODEL_PATH = ROOT_DIR / "models" / "audio_svm.joblib"


# Vérifier l'existence du modèle
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Modèle audio introuvable : {MODEL_PATH}"
    )


# Charger le modèle entraîné
saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
feature_columns = saved_model["feature_columns"]
classes = saved_model["classes"]


def predict_audio_emotion(features: dict) -> dict:
    """
    Prédit l'expression vocale à partir des caractéristiques acoustiques.
    """

    row = {}

    for column in feature_columns:
        if column not in features:
            raise ValueError(
                f"Caractéristique manquante : {column}"
            )

        row[column] = features[column]

    input_data = pd.DataFrame(
        [row],
        columns=feature_columns
    )

    prediction = model.predict(input_data)[0]

    decision_scores = model.decision_function(input_data)[0]

    score_ranking = sorted(
        zip(classes, decision_scores),
        key=lambda item: item[1],
        reverse=True
    )

    return {
        "predicted_expression": str(prediction),
        "model": "SVM RBF",
        "decision_scores": {
            str(label): round(float(score), 4)
            for label, score in zip(classes, decision_scores)
        },
        "top_3_expressions": [
            {
                "expression": str(label),
                "decision_score": round(float(score), 4)
            }
            for label, score in score_ranking[:3]
        ],
        "classes": [str(label) for label in classes]
    }
