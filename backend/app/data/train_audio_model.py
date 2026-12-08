
from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

DATASET_PATH = Path(
    r"C:\Users\asus\Desktop\Voxia\datasets\CaFE"
)

FEATURES_PATH = DATASET_PATH / "cafe_audio_features.csv"

df = pd.read_csv(FEATURES_PATH)

# Récupérer les séparations officielles par acteur
metadata = pd.read_csv(DATASET_PATH / "cafe_metadata.csv")

df["actor_id"] = df["actor_id"].astype(str).str.zfill(2)
metadata["actor_id"] = metadata["actor_id"].astype(str).str.zfill(2)

split_mapping = (
    metadata[["file_path", "split"]]
    .drop_duplicates(subset="file_path")
)

df = df.merge(
    split_mapping,
    on="file_path",
    how="left",
    validate="one_to_one"
)

if df["split"].isna().any():
    raise ValueError("Certains fichiers n'ont pas de séparation.")

# Sélectionner uniquement les 36 caractéristiques acoustiques
feature_columns = [
    col for col in df.columns
    if col.startswith((
        "mfcc_", "rms_", "zcr_",
        "centroid_", "bandwidth_", "pitch_"
    ))
]

X = df[feature_columns]
y = df["emotion"]
splits = df["split"]

# Séparer les données
X_train = X[splits == "train"]
y_train = y[splits == "train"]

X_val = X[splits == "validation"]
y_val = y[splits == "validation"]


# Pipeline : normalisation + SVM
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(class_weight="balanced"))
])

# Configurations à tester
param_grid = {
    "svm__kernel": ["rbf", "linear"],
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", "auto"]
}

# Validation croisée par acteur
cv = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

groups_train = df.loc[X_train.index, "actor_id"].astype(str)

# Recherche des meilleurs paramètres
search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

print("Optimisation du SVM...")
search.fit(
    X_train,
    y_train,
    groups=groups_train
)

# Meilleur modèle trouvé
model = search.best_estimator_

print("\nMeilleurs paramètres :")
print(search.best_params_)

print("\nMeilleur Macro F1 en validation croisée :")
print(round(search.best_score_, 4))

# Évaluation finale sur notre validation externe
print("\nÉvaluation sur les acteurs 09 et 10...")

predictions = model.predict(X_val)

print("\nAccuracy :", round(
    accuracy_score(y_val, predictions), 4
))

print("Balanced Accuracy :", round(
    balanced_accuracy_score(y_val, predictions), 4
))

print("Macro F1-score :", round(
    f1_score(y_val, predictions, average="macro"), 4
))

print("\nRapport de classification :")
print(classification_report(
    y_val,
    predictions,
    zero_division=0
))

# Matrice de confusion
cm = confusion_matrix(
    y_val,
    predictions,
    labels=model.classes_
)

cm_df = pd.DataFrame(
    cm,
    index=model.classes_,
    columns=model.classes_
)

print("\nMatrice de confusion :")
print(cm_df)

# Sauvegarder la matrice
output_path = DATASET_PATH / "svm_confusion_matrix.csv"
cm_df.to_csv(output_path, encoding="utf-8-sig")

print("\nMatrice sauvegardée :", output_path)

print("\n========== RANDOM FOREST ==========")

rf_model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Entraînement...")
rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_val)

print("\nAccuracy :",
      round(accuracy_score(y_val, rf_predictions), 4))

print("Balanced Accuracy :",
      round(balanced_accuracy_score(y_val, rf_predictions), 4))

print("Macro F1-score :",
      round(f1_score(y_val, rf_predictions, average="macro"), 4))

print("\nRapport de classification :")
print(classification_report(
    y_val,
    rf_predictions,
    zero_division=0
))
