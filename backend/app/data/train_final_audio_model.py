
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Chemins du projet
ROOT_DIR = Path(__file__).resolve().parents[3]
DATASET_DIR = ROOT_DIR / "datasets" / "CaFE"
MODELS_DIR = ROOT_DIR / "models"

FEATURES_FILE = DATASET_DIR / "cafe_audio_features.csv"
METADATA_FILE = DATASET_DIR / "cafe_metadata.csv"

MODEL_FILE = MODELS_DIR / "audio_svm.joblib"


def main():

    print("Chargement des caractéristiques audio...")

    df = pd.read_csv(FEATURES_FILE)
    metadata = pd.read_csv(METADATA_FILE)

    df["actor_id"] = df["actor_id"].astype(str).str.zfill(2)
    metadata["actor_id"] = metadata["actor_id"].astype(str).str.zfill(2)

    split_mapping = metadata[
        ["file_path", "split"]
    ].drop_duplicates(subset="file_path")

    df = df.merge(
        split_mapping,
        on="file_path",
        how="left",
        validate="one_to_one"
    )

    if df["split"].isna().any():
        raise ValueError("Des fichiers n'ont pas de séparation.")

    # Sélection des 36 caractéristiques audio
    prefixes = (
        "mfcc_",
        "rms_",
        "zcr_",
        "centroid_",
        "bandwidth_",
        "pitch_"
    )

    feature_columns = [
        col for col in df.columns
        if col.startswith(prefixes)
    ]

    if len(feature_columns) != 36:
        raise ValueError(
            f"36 caractéristiques attendues, {len(feature_columns)} trouvées."
        )

    # Entraînement + validation uniquement
    final_data = df[df["split"].isin(["train", "validation"])].copy()

    X = final_data[feature_columns]
    y = final_data["emotion"]

    print(f"Nombre de fichiers utilisés : {len(final_data)}")
    print(f"Nombre de caractéristiques : {len(feature_columns)}")
    print("\nRépartition des classes :")
    print(y.value_counts())

    # SVM avec les meilleurs paramètres trouvés
    final_model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            C=100,
            gamma="scale",
            kernel="rbf",
            class_weight="balanced"
        ))
    ])

    print("\nEntraînement du SVM final...")
    final_model.fit(X, y)

    # Sauvegarde
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump({
        "model": final_model,
        "feature_columns": feature_columns,
        "classes": final_model.classes_.tolist(),
        "model_name": "SVM RBF"
    }, MODEL_FILE)

    print("\nModèle sauvegardé avec succès !")
    print(MODEL_FILE)


if __name__ == "__main__":
    main()
