
from pathlib import Path
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC

ROOT_DIR = Path(__file__).resolve().parents[3]
DATASET_DIR = ROOT_DIR / "datasets" / "CaFE"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Charger les données
features_df = pd.read_csv(DATASET_DIR / "cafe_audio_features.csv")
metadata_df = pd.read_csv(DATASET_DIR / "cafe_metadata.csv")

features_df["actor_id"] = (
    features_df["actor_id"].astype(str).str.zfill(2)
)
metadata_df["actor_id"] = (
    metadata_df["actor_id"].astype(str).str.zfill(2)
)

# Récupérer les partitions
split_mapping = metadata_df[
    ["file_path", "split"]
].drop_duplicates(subset="file_path")

df = features_df.merge(
    split_mapping,
    on="file_path",
    how="left",
    validate="one_to_one"
)

# Utiliser uniquement les acteurs 01 à 10
train_df = df[df["split"].isin(["train", "validation"])].copy()

# Reprendre exactement les 36 caractéristiques du modèle actuel
current_model = joblib.load(MODELS_DIR / "audio_svm.joblib")
feature_columns = current_model["feature_columns"]

X = train_df[feature_columns]
y = train_df["emotion"]

# Modèle PCA + SVM
model = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.99)),
    ("svm", SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        class_weight="balanced"
    ))
])

print("Entraînement du modèle PCA + SVM...")
print(f"Nombre d'échantillons : {len(X)}")
print(f"Nombre de caractéristiques initiales : {len(feature_columns)}")

model.fit(X, y)

# Sauvegarder séparément sans écraser le modèle actuel
artifact = {
    "model": model,
    "feature_columns": feature_columns,
    "classes": list(model.classes_),
    "model_name": "SVM RBF + PCA",
    "training_actors": sorted(train_df["actor_id"].unique().tolist()),
    "training_samples": len(train_df)
}

output_path = MODELS_DIR / "audio_svm_pca.joblib"
joblib.dump(artifact, output_path)

print("\nModèle PCA sauvegardé avec succès !")
print(f"Fichier : {output_path}")
print(f"Classes : {artifact['classes']}")
print(f"Échantillons : {artifact['training_samples']}")
print(f"Composantes PCA conservant 99 % de la variance : "
      f"{model.named_steps['pca'].n_components_}")
