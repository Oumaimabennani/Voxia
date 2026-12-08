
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

ROOT_DIR = Path(__file__).resolve().parents[3]
DATASET_DIR = ROOT_DIR / "datasets" / "CaFE"
MODELS_DIR = ROOT_DIR / "models"

features = pd.read_csv(DATASET_DIR / "cafe_audio_features.csv")
metadata = pd.read_csv(DATASET_DIR / "cafe_metadata.csv")

df = features.merge(
    metadata[["file_path", "split"]],
    on="file_path",
    how="left",
    validate="one_to_one"
)

test_df = df[df["split"] == "test"].copy()

print("Nombre de fichiers test :", len(test_df))
print("Acteurs test :", sorted(test_df["actor_id"].unique()))

for name, filename in [
    ("SVM_Baseline", "audio_svm.joblib"),
    ("SVM_PCA", "audio_svm_pca.joblib")
]:
    artifact = joblib.load(MODELS_DIR / filename)

    X = test_df[artifact["feature_columns"]]
    y_true = test_df["emotion"]
    y_pred = artifact["model"].predict(X)

    print("\n" + "=" * 45)
    print("MODELE :", name)
    print("=" * 45)

    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Balanced Accuracy :", balanced_accuracy_score(y_true, y_pred))
    print("Macro F1 :", f1_score(y_true, y_pred, average="macro"))

    print("\nRapport :")
    print(classification_report(y_true, y_pred, zero_division=0))

    print("Matrice de confusion :")
    print(confusion_matrix(y_true, y_pred, labels=artifact["classes"]))

print("\nComparaison sur le jeu de test terminée.")
