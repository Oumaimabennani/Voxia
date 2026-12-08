
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Chemins
ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "datasets" / "CaFE"
MODEL_PATH = ROOT_DIR / "models" / "audio_svm.joblib"

FEATURES_PATH = DATASET_DIR / "cafe_audio_features.csv"
METADATA_PATH = DATASET_DIR / "cafe_metadata.csv"

# Charger les données
features_df = pd.read_csv(FEATURES_PATH)
metadata_df = pd.read_csv(METADATA_PATH)

features_df["actor_id"] = (
    features_df["actor_id"].astype(str).str.zfill(2)
)

metadata_df["actor_id"] = (
    metadata_df["actor_id"].astype(str).str.zfill(2)
)

# Récupérer les séparations
split_mapping = metadata_df[
    ["file_path", "split"]
].drop_duplicates(subset="file_path")

df = features_df.merge(
    split_mapping,
    on="file_path",
    how="left",
    validate="one_to_one"
)

if df["split"].isna().any():
    raise ValueError("Des fichiers n'ont pas de séparation.")

# Charger le modèle final déjà entraîné
saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
feature_columns = saved_model["feature_columns"]

# Garder uniquement les acteurs 11 et 12
test_df = df[df["split"] == "test"].copy()

if set(test_df["actor_id"].unique()) != {"11", "12"}:
    raise ValueError("Le jeu de test ne contient pas exactement les acteurs 11 et 12.")

X_test = test_df[feature_columns]
y_test = test_df["emotion"]

# Prédictions
predictions = model.predict(X_test)

# Métriques
print("\n========== ÉVALUATION FINALE VOXIA ==========")

print("\nNombre de fichiers :", len(test_df))
print("Acteurs testés :", sorted(test_df["actor_id"].unique()))

print("\nAccuracy :",
      round(accuracy_score(y_test, predictions), 4))

print("Balanced Accuracy :",
      round(balanced_accuracy_score(y_test, predictions), 4))

print("Macro F1-score :",
      round(f1_score(y_test, predictions, average="macro"), 4))

print("\nRapport de classification :")

print(classification_report(
    y_test,
    predictions,
    labels=saved_model["classes"],
    zero_division=0
))

# Matrice de confusion
cm = confusion_matrix(
    y_test,
    predictions,
    labels=saved_model["classes"]
)

cm_df = pd.DataFrame(
    cm,
    index=saved_model["classes"],
    columns=saved_model["classes"]
)

print("\nMatrice de confusion :")
print(cm_df)

# Sauvegarder les résultats
output_path = DATASET_DIR / "final_audio_test_results.csv"

results_df = test_df[
    ["file_path", "actor_id", "emotion"]
].copy()

results_df["predicted_emotion"] = predictions

results_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nRésultats détaillés sauvegardés :", output_path)
print("\nÉvaluation terminée.")
