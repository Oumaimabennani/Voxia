
from collections import Counter, defaultdict


FACE_TO_AUDIO = {
    "angry": "Colere",
    "disgust": "Degout",
    "happy": "Joie",
    "neutral": "Neutre",
    "fear": "Peur",
    "surprise": "Surprise",
    "sad": "Tristesse"
}

NEGATIVE_EXPRESSIONS = {
    "Colere",
    "Degout",
    "Peur",
    "Tristesse"
}


def get_text_polarity(text_result: dict) -> str:
    if text_result.get("status") != "success":
        return "unknown"

    sentiment = str(
        text_result.get("sentiment", "")
    ).lower().strip()

    if sentiment in {"1 star", "2 stars", "2 star"}:
        return "negative"

    if sentiment in {"3 stars", "3 star"}:
        return "neutral"

    if sentiment in {"4 stars", "4 star", "5 stars", "5 star"}:
        return "positive"

    return "unknown"


def get_expression_polarity(expression: str | None) -> str:
    if not expression:
        return "unknown"

    if expression == "Joie":
        return "positive"

    if expression == "Neutre":
        return "neutral"

    if expression in NEGATIVE_EXPRESSIONS:
        return "negative"

    return "unknown"


def get_face_expression(vision_result: dict) -> dict:
    """
    Combine les prédictions dominantes et les scores
    DeepFace de toutes les images exploitables.
    """

    predictions = []
    score_values = defaultdict(list)

    for frame in vision_result.get("frames", []):

        analysis = frame.get("analysis", {})

        if analysis.get("status") != "success":
            continue

        expression = analysis.get("predicted_expression")

        if expression:
            normalized = FACE_TO_AUDIO.get(
                str(expression).lower()
            )

            if normalized:
                predictions.append(normalized)

        scores = analysis.get("scores", {})

        for label, score in scores.items():

            normalized = FACE_TO_AUDIO.get(
                str(label).lower()
            )

            if normalized is None:
                continue

            try:
                score = float(score)

                if score >= 0:
                    score_values[normalized].append(score)

            except (ValueError, TypeError):
                continue

    if not predictions:
        return {
            "expression": None,
            "distribution": {},
            "average_scores": {},
            "analyzed_frames": 0,
            "tied_expressions": []
        }

    counts = Counter(predictions)
    total = len(predictions)

    distribution = {
        expression: round(count / total * 100, 2)
        for expression, count in counts.items()
    }

    average_scores = {
        expression: round(
            sum(values) / len(values), 2
        )
        for expression, values in score_values.items()
        if values
    }

    if average_scores:

        max_score = max(average_scores.values())

        winners = [
            expression
            for expression, score in average_scores.items()
            if abs(score - max_score) < 0.01
        ]

        dominant_expression = (
            winners[0] if len(winners) == 1 else None
        )

    else:

        max_count = max(counts.values())

        winners = [
            expression
            for expression, count in counts.items()
            if count == max_count
        ]

        dominant_expression = (
            winners[0] if len(winners) == 1 else None
        )

    return {
        "expression": dominant_expression,
        "distribution": distribution,
        "average_scores": average_scores,
        "analyzed_frames": total,
        "tied_expressions": (
            winners if len(winners) > 1 else []
        )
    }


def fuse_multimodal(
    vision_result: dict,
    audio_result: dict,
    text_result: dict
) -> dict:

    face_result = get_face_expression(vision_result)

    face_expression = face_result["expression"]

    audio_expression = audio_result.get(
        "predicted_expression"
    )

    valid_audio_classes = set(FACE_TO_AUDIO.values())

    if audio_expression not in valid_audio_classes:
        audio_expression = None

    text_polarity = get_text_polarity(text_result)

    face_polarity = get_expression_polarity(
        face_expression
    )

    audio_polarity = get_expression_polarity(
        audio_expression
    )

    modalities = {
        "face": face_polarity,
        "audio": audio_polarity,
        "text": text_polarity
    }

    available = {
        name: polarity
        for name, polarity in modalities.items()
        if polarity != "unknown"
    }

    if not available:

        overall = "insufficient_information"
        agreement = "insufficient_information"
        vote_counts = {}

    else:

        counts = Counter(available.values())
        vote_counts = dict(counts)

        max_votes = max(counts.values())

        winners = [
            polarity
            for polarity, votes in counts.items()
            if votes == max_votes
        ]

        if len(winners) > 1:

            overall = "undetermined"
            agreement = "tie"

        else:

            overall = winners[0]

            if max_votes == len(available):
                agreement = "full_agreement"

            else:
                agreement = "majority_agreement"

    return {
        "expressions": {
            "face": face_expression,
            "audio": audio_expression
        },

        "face_analysis": {
            "distribution": face_result["distribution"],
            "average_scores": face_result["average_scores"],
            "analyzed_frames": face_result["analyzed_frames"],
            "tied_expressions": face_result["tied_expressions"]
        },

        "text_polarity": text_polarity,
        "modalities_polarity": modalities,
        "available_modalities": list(available.keys()),
        "vote_counts": vote_counts,
        "overall_polarity": overall,
        "agreement": agreement,
        "fusion_method": "rule_based_majority_voting_with_face_score_averaging",

        "interpretation_note": (
            "The result represents estimated facial expressions, "
            "vocal expressions and textual polarity, not a person's "
            "internal emotional state."
        )
    }
