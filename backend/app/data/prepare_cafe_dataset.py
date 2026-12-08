
from pathlib import Path
import pandas as pd
import soundfile as sf

# Chemin du dataset
DATASET_PATH = Path(
    r"C:\Users\asus\Desktop\Voxia\datasets\CaFE"
)

# Correspondance des émotions
EMOTIONS = {
    "C": "Colere",
    "D": "Degout",
    "J": "Joie",
    "N": "Neutre",
    "P": "Peur",
    "S": "Surprise",
    "T": "Tristesse"
}

rows = []

# Parcourir tous les fichiers WAV
for audio_path in DATASET_PATH.rglob("*.wav"):

    # Exemple : 01-C-1-1.wav
    parts = audio_path.stem.split("-")

    if len(parts) != 4:
        print("Nom ignoré :", audio_path.name)
        continue

    actor, emotion_code, intensity_code, sentence = parts

    # Vérifier les informations du fichier
    if emotion_code not in EMOTIONS:
        print("Émotion inconnue :", audio_path.name)
        continue

    # Lire les métadonnées audio
    info = sf.info(audio_path)

    # Neutralité : l'intensité n'est pas applicable
    if emotion_code == "N":
        intensity = None
    else:
        intensity = {
            "1": "Faible",
            "2": "Fort"
        }.get(intensity_code)

    rows.append({
        "file_path": str(audio_path),
        "actor_id": actor,
        "emotion": EMOTIONS[emotion_code],
        "emotion_code": emotion_code,
        "intensity": intensity,
        "sentence_id": int(sentence),
        "duration": round(info.duration, 3),
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "subtype": info.subtype
    })

# Créer le DataFrame
df = pd.DataFrame(rows)

# Trier les données
df = df.sort_values(
    by=["actor_id", "emotion_code", "intensity", "sentence_id"],
    na_position="first"
).reset_index(drop=True)

# Enregistrer le CSV
output_path = DATASET_PATH / "cafe_metadata.csv"

df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

# Afficher le résumé
print("\n===== INVENTAIRE CaFE =====")
print("Nombre de fichiers :", len(df))
print("\nRépartition des émotions :")
print(df["emotion"].value_counts())
print("\nRépartition des intensités :")
print(df["intensity"].value_counts(dropna=False))
print("\nFichier créé :", output_path)
