
from pathlib import Path
import pandas as pd

# Chemin du fichier CSV
DATASET_PATH = Path(
    r"C:\Users\asus\Desktop\Voxia\datasets\CaFE"
)

CSV_PATH = DATASET_PATH / "cafe_metadata.csv"

# Charger les métadonnées
df = pd.read_csv(CSV_PATH)

# Conserver les identifiants des acteurs sur 2 chiffres
df["actor_id"] = df["actor_id"].astype(str).str.zfill(2)

# Séparation par acteur
TRAIN_ACTORS = [f"{i:02d}" for i in range(1, 9)]
VALIDATION_ACTORS = ["09", "10"]
TEST_ACTORS = ["11", "12"]


def assign_split(actor_id):

    if actor_id in TRAIN_ACTORS:
        return "train"

    elif actor_id in VALIDATION_ACTORS:
        return "validation"

    elif actor_id in TEST_ACTORS:
        return "test"


# Ajouter la colonne split
df["split"] = df["actor_id"].apply(assign_split)

# Vérifier qu'aucun acteur n'est oublié
if df["split"].isna().any():
    raise ValueError("Certains acteurs n'ont pas de split.")

# Créer les fichiers séparés
for split_name in ["train", "validation", "test"]:

    split_df = df[df["split"] == split_name]

    output_path = DATASET_PATH / f"cafe_{split_name}.csv"

    split_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"{split_name.upper()} : {len(split_df)} fichiers")
    print("Acteurs :", sorted(split_df["actor_id"].unique()))
    print("Fichier :", output_path)
    print("-" * 40)

# Sauvegarder aussi le CSV complet avec la colonne split
df.to_csv(
    CSV_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\nSéparation terminée avec succès !")
