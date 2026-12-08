
from pathlib import Path
from functools import partial

import joblib
import pandas as pd

from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

# ==========================================
# CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[3]
DATASET_DIR = ROOT_DIR / "datasets" / "CaFE"

FEATURES_PATH = DATASET_DIR / "cafe_audio_features.csv"
METADATA_PATH = DATASET_DIR / "cafe_metadata.csv"
MODEL_PATH = ROOT_DIR / "models" / "audio_svm.joblib"

# ==========================================
# CHARGEMENT DES DONNEES
# ==========================================

print("Chargement des données...")

features_df = pd.read_csv(FEATURES_PATH)
metadata_df = pd.read_csv(METADATA_PATH)

features_df["actor_id"] = (
    features_df["actor_id"].astype(str).str.zfill(2)
)

metadata_df["actor_id"] = (
    metadata_df["actor_id"].astype(str).str.zfill(2)
)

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
    raise ValueError("Séparation manquante dans les métadonnées.")

# Reprendre exactement les caractéristiques du modèle actuel
saved_model = joblib.load(MODEL_PATH)
feature_columns = saved_model["feature_columns"]

# Entraînement : acteurs 01 à 08
train_df = df[df["split"] == "train"].copy()

# Validation : acteurs 09 et 10
val_df = df[df["split"] == "validation"].copy()

X_train = train_df[feature_columns]
y_train = train_df["emotion"]
groups_train = train_df["actor_id"]

X_val = val_df[feature_columns]
y_val = val_df["emotion"]

print("Fichiers d'entraînement :", len(X_train))
print("Fichiers de validation :", len(X_val))
print("Acteurs d'entraînement :", sorted(groups_train.unique()))

# ==========================================
# VALIDATION CROISEE PAR ACTEUR
# ==========================================

cv = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

# ==========================================
# APPROCHE 1 : SVM DE BASE
# ==========================================

baseline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        gamma="scale",
        class_weight="balanced"
    ))
])

baseline_grid = {
    "svm__C": [1, 10, 100]
}

# ==========================================
# APPROCHE 2 : SELECTION DE CARACTERISTIQUES
# ==========================================

feature_selection = Pipeline([
    ("scaler", StandardScaler()),
    ("selection", SelectKBest(
        score_func=partial(
            mutual_info_classif,
            random_state=42
        )
    )),
    ("svm", SVC(
        kernel="rbf",
        gamma="scale",
        class_weight="balanced"
    ))
])

selection_grid = {
    "selection__k": [10, 20, 30],
    "svm__C": [1, 10, 100]
}

# ==========================================
# APPROCHE 3 : REDUCTION DE DIMENSION PCA
# ==========================================

pca_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA()),
    ("svm", SVC(
        kernel="rbf",
        gamma="scale",
        class_weight="balanced"
    ))
])

pca_grid = {
    "pca__n_components": [0.90, 0.95, 0.99],
    "svm__C": [1, 10, 100]
}

# ==========================================
# COMPARAISON
# ==========================================

experiments = {
    "SVM_Baseline": (baseline, baseline_grid),
    "SVM_Feature_Selection": (
        feature_selection,
        selection_grid
    ),
    "SVM_PCA": (pca_pipeline, pca_grid)
}

results = []
best_models = {}

for name, (pipeline, param_grid) in experiments.items():

    print("\n" + "=" * 55)
    print("EXPERIENCE :", name)
    print("=" * 55)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        verbose=1,
        error_score="raise"
    )

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    best_model = search.best_estimator_
    predictions = best_model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    balanced_accuracy = balanced_accuracy_score(
        y_val, predictions
    )
    macro_f1 = f1_score(
        y_val, predictions, average="macro"
    )

    best_models[name] = best_model

    results.append({
        "model": name,
        "cv_macro_f1": search.best_score_,
        "validation_accuracy": accuracy,
        "validation_balanced_accuracy": balanced_accuracy,
        "validation_macro_f1": macro_f1,
        "best_parameters": str(search.best_params_)
    })

    print("\nMeilleurs paramètres :")
    print(search.best_params_)

    print(
        "\nMacro F1 en validation croisée :",
        round(search.best_score_, 4)
    )

    print("\nRésultats sur les acteurs 09 et 10 :")
    print("Accuracy :", round(accuracy, 4))
    print("Balanced Accuracy :", round(balanced_accuracy, 4))
    print("Macro F1 :", round(macro_f1, 4))

    print("\nRapport par catégorie :")
    print(classification_report(
        y_val,
        predictions,
        zero_division=0
    ))

# ==========================================
# TABLEAU COMPARATIF
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="validation_macro_f1",
    ascending=False
)

print("\n" + "=" * 65)
print("COMPARAISON FINALE DES APPROCHES")
print("=" * 65)

print(results_df.to_string(index=False))

output_path = DATASET_DIR / "audio_method_comparison.csv"

results_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nRésultats sauvegardés :", output_path)
print("\nExpériences terminées.")
