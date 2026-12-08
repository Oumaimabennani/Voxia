
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from functools import partial

# Chemins
ROOT_DIR = Path(__file__).resolve().parents[3]
DATASET_DIR = ROOT_DIR / "datasets" / "CaFE"

features_df = pd.read_csv(
    DATASET_DIR / "cafe_audio_features.csv"
)

metadata_df = pd.read_csv(
    DATASET_DIR / "cafe_metadata.csv"
)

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

saved_model = joblib.load(
    ROOT_DIR / "models" / "audio_svm.joblib"
)

feature_columns = saved_model["feature_columns"]

train_df = df[df["split"] == "train"].copy()

X = train_df[feature_columns]
y = train_df["emotion"]
groups = train_df["actor_id"]

# Trois configurations retenues lors de l'expérience précédente
models = {
    "SVM_Baseline": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=100,
            gamma="scale",
            class_weight="balanced"
        ))
    ]),

    "SVM_Feature_Selection": Pipeline([
        ("scaler", StandardScaler()),
        ("selection", SelectKBest(
            score_func=partial(
                mutual_info_classif,
                random_state=42
            ),
            k=30
        )),
        ("svm", SVC(
            kernel="rbf",
            C=1,
            gamma="scale",
            class_weight="balanced"
        ))
    ]),

    "SVM_PCA": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.99)),
        ("svm", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced"
        ))
    ])
}

# Cinq répétitions avec des découpages différents
random_states = [7, 21, 42, 100, 123]

results = []

print("Évaluation de la stabilité par acteur...")
print("Nombre de répétitions :", len(random_states))
print("Nombre de folds par répétition : 4")

for name, model in models.items():

    print("\n======================================")
    print("MODELE :", name)
    print("======================================")

    scores = []

    for seed in random_states:

        cv = StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=seed
        )

        folds = list(cv.split(X, y, groups))

        fold_scores = cross_val_score(
            model,
            X,
            y,
            cv=folds,
            scoring="f1_macro",
            n_jobs=1
        )

        scores.extend(fold_scores)

        print(
            f"Seed {seed} : "
            f"{fold_scores.mean():.4f}"
        )

    mean_score = sum(scores) / len(scores)

    std_score = pd.Series(scores).std(ddof=1)

    results.append({
        "model": name,
        "mean_macro_f1": mean_score,
        "std_macro_f1": std_score,
        "minimum": min(scores),
        "maximum": max(scores)
    })

    print("\nMoyenne :", round(mean_score, 4))
    print("Écart-type :", round(std_score, 4))
    print("Minimum :", round(min(scores), 4))
    print("Maximum :", round(max(scores), 4))

results_df = pd.DataFrame(results).sort_values(
    "mean_macro_f1",
    ascending=False
)

print("\n========== COMPARAISON DE STABILITE ==========")
print(results_df.to_string(index=False))

output_path = DATASET_DIR / "audio_stability_results.csv"

results_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nRésultats sauvegardés :", output_path)
