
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

metadata["actor_id"] = metadata["actor_id"].astype(str).str.zfill(2)

df = features.merge(
    metadata[["file_path", "split"]],
    on="file_path",
    how="left",
    validate="one_to_one"
)

validation = df[df["split"] == "validation"].copy()

models = {
    "SVM_Baseline": "audio_svm.joblib",
    "SVM_PCA": "audio_svm_pca.joblib"
}

results = []

for name, filename in models.items():

    artifact = joblib.load(MODELS_DIR / filename)

    X = validation[artifact["feature_columns"]]
    y_true = validation["emotion"]

    y_pred = artifact["model"].predict(X)

    accuracy = accuracy_score(y_true, y_pred)
    balanced = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    results.append({
        "model": name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "macro_f1": macro_f1
    })

    print("\n" + "=" * 50)
    print("MODELE :", name)
    print("=" * 50)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Balanced Accuracy : {balanced:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")

    print("\nRapport de classification :")
    print(classification_report(y_true, y_pred, zero_division=0))

    print("Matrice de confusion :")
    print(confusion_matrix(
        y_true,
        y_pred,
        labels=artifact["classes"]
    ))

comparison = pd.DataFrame(results)

print("\n========== COMPARAISON FINALE ==========")
print(comparison.to_string(index=False))

comparison.to_csv(
    DATASET_DIR / "final_model_comparison.csv",
    index=False
)

print("\nComparaison sauvegardée avec succès.")
