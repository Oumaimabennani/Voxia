
def fuse_audio_text(
    audio_emotion: dict,
    text_sentiment: dict
) -> dict:
    """
    Compare les résultats des modèles audio et texte.
    Il s'agit d'une fusion heuristique, pas d'un modèle entraîné.
    """

    audio_expression = audio_emotion.get("predicted_expression")

    sentiment_label = str(
        text_sentiment.get("sentiment", "")
    ).lower()

    # Normalisation de la polarité textuelle
    if "1 star" in sentiment_label or "2 star" in sentiment_label:
        text_polarity = "negative"
    elif "3 star" in sentiment_label:
        text_polarity = "neutral"
    elif "4 star" in sentiment_label or "5 star" in sentiment_label:
        text_polarity = "positive"
    else:
        text_polarity = "unknown"

    negative_expressions = {
        "Colere", "Degout", "Peur", "Tristesse"
    }

    positive_expressions = {
        "Joie"
    }

    if text_polarity == "unknown" or not audio_expression:
        agreement = "insufficient_information"

    elif (
        audio_expression in negative_expressions
        and text_polarity == "negative"
    ):
        agreement = "consistent_negative_signals"

    elif (
        audio_expression in positive_expressions
        and text_polarity == "positive"
    ):
        agreement = "consistent_positive_signals"

    elif (
        audio_expression == "Neutre"
        and text_polarity == "neutral"
    ):
        agreement = "consistent_neutral_signals"

    else:
        agreement = "divergent_signals"

    return {
        "audio_expression": audio_expression,
        "text_polarity": text_polarity,
        "agreement": agreement,
        "fusion_method": "rule_based"
    }
