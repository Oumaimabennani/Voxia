
from pathlib import Path
import joblib
import pandas as pd

from sklearn.metrics import accuracy_score

ROOT_DIR = Path(__file__).resolve().parents[3]
DATASET_DIR = ROOT_DIR / "datasets" / "CaFE"
MODELS_DIR = ROOT_DIR / "models"

features = pd.read_csv(DATASET_DIR / "cafe_audio_features.csv")
metadata = pd.read_csv(DATASET_DIR / "cafe_metadata.csv")

print("Lignes features :", len(features))
print("Lignes metadata :", len(metadata))
print("Doublons features :", features["file_path"].duplicated().sum())
print("Doublons metadata :", metadata["file_path"].duplicated().sum())

# Ajouter uniquement la colonne split.
# actor_id et emotion sont déjà présents dans features.
df = features.merge(
    metadata[["file_path", "split"]],
    on="file_path",
    how="left",
    validate="one_to_one"
)

print("\nRépartition des partitions :")
print(df["split"].value_counts(dropna=False))

validation = df[df["split"] == "validation"].copy()

print("\nRépartition des acteurs en validation :")
print(validation["actor_id"].value_counts())

print("\nRépartition des émotions :")
print(validation["emotion"].value_counts())

print("\nExemples de fichiers :")
print(validation[["file_path", "actor_id", "emotion"]].head(10).to_string(index=False))

for filename in ["audio_svm.joblib", "audio_svm_pca.joblib"]:
    artifact = joblib.load(MODELS_DIR / filename)

    X = validation[artifact["feature_columns"]]
    y = validation["emotion"]
    predictions = artifact["model"].predict(X)

    print("\n" + "=" * 45)
    print("Modèle :", filename)
    print("Accuracy :", accuracy_score(y, predictions))
    print("Prédictions correctes :", (predictions == y).sum(), "/", len(y))

    result = pd.DataFrame({
        "file_path": validation["file_path"].to_numpy()[:15],
        "actor_id": validation["actor_id"].to_numpy()[:15],
        "true": y.to_numpy()[:15],
        "predicted": predictions[:15]
    })

    print(result.to_string(index=False))

print("\nDiagnostic terminé.")
