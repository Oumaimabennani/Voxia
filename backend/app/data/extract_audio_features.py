
from pathlib import Path

import librosa
import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_PATH = Path(
    r"C:\Users\asus\Desktop\Voxia\datasets\CaFE"
)

SAMPLE_RATE = 16000


# ==========================================
# EXTRACTION DES CARACTERISTIQUES
# ==========================================

def extract_features(audio_path):

    # Charger et convertir l'audio en mono 16 kHz
    signal, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # MFCC : 13 coefficients
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=13
    )

    # RMS Energy
    rms = librosa.feature.rms(y=signal)[0]

    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(
        y=signal
    )[0]

    # Spectral Centroid
    centroid = librosa.feature.spectral_centroid(
        y=signal,
        sr=sr
    )[0]

    # Spectral Bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(
        y=signal,
        sr=sr
    )[0]

    # Pitch : fréquence fondamentale
    pitch = librosa.yin(
        signal,
        fmin=65,
        fmax=400,
        sr=sr
    )

    # Construire le vecteur de caractéristiques
    features = {}

    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)

    features["zcr_mean"] = np.mean(zcr)
    features["zcr_std"] = np.std(zcr)

    features["centroid_mean"] = np.mean(centroid)
    features["centroid_std"] = np.std(centroid)

    features["bandwidth_mean"] = np.mean(bandwidth)
    features["bandwidth_std"] = np.std(bandwidth)

    features["pitch_mean"] = np.mean(pitch)
    features["pitch_std"] = np.std(pitch)

    return features


# ==========================================
# TRAITEMENT DU DATASET
# ==========================================

def process_dataset():

    metadata_path = DATASET_PATH / "cafe_metadata.csv"

    df = pd.read_csv(metadata_path)

    results = []

    print("Début de l'extraction des caractéristiques...\n")

    for index, row in df.iterrows():

        audio_path = Path(row["file_path"])

        try:

            features = extract_features(audio_path)

            record = {
                "file_path": row["file_path"],
                "actor_id": str(row["actor_id"]).zfill(2),
                "emotion": row["emotion"],
                "emotion_code": row["emotion_code"],
                "intensity": row["intensity"],
                "sentence_id": row["sentence_id"],
                **features
            }

            results.append(record)

            if (index + 1) % 50 == 0:
                print(
                    f"{index + 1}/{len(df)} fichiers traités"
                )

        except Exception as error:

            print(
                f"Erreur avec {audio_path.name} : {error}"
            )

    features_df = pd.DataFrame(results)

    output_path = DATASET_PATH / "cafe_audio_features.csv"

    features_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nExtraction terminée !")
    print("Fichiers traités :", len(features_df))
    print("Nombre de caractéristiques :", len(features_df.columns) - 6)
    print("Fichier créé :", output_path)


if __name__ == "__main__":
    process_dataset()
