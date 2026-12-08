
from transformers import pipeline

# Nom du modèle français préentraîné
MODEL_NAME = "cmarkea/distilcamembert-base-sentiment"

# Chargement du modèle sur le CPU
classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    device=-1
)


def analyze_text_sentiment(text: str) -> dict:
    """
    Analyse le sentiment exprimé dans un texte français.
    """

    # Vérifier que le texte n'est pas vide
    if not text or not text.strip():
        raise ValueError("Le texte est vide.")

    # Effectuer la classification
    result = classifier(text[:512])[0]

    # Récupérer le résultat
    label = result["label"]
    score = float(result["score"])

    return {
        "sentiment": label,
        "confidence": round(score, 4),
        "model": MODEL_NAME
    }
if __name__ == "__main__":

    text = "bonjour voxia je suis vraiment très déçue je je sais pas qu'est ce que je fais"

    import json

    result = analyze_text_sentiment(text)

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))