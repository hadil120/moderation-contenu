"""Etape 2 : validation des donnees brutes (data/interim/<split>_raw.csv).

Chaque controle produit une ligne (nom, split, valeur, seuil, passed, critique ?).
- controle critique en echec  -> le pipeline s'arrete (QualityError)
- controle non critique       -> simple avertissement dans les logs et le rapport
"""
from pathlib import Path

import pandas as pd

from src.utils import enforce, get_logger, make_check

REQUIRED_COLUMNS = ["id", "img", "text"]


def validate_raw(params):
    log = get_logger("validation", params)
    q = params["quality"]
    max_chars = params["text"]["max_chars"]
    interim = Path(params["paths"]["interim_dir"])
    raw = Path(params["paths"]["raw_dir"])
    labeled = params["data"]["labeled_splits"]

    checks = []
    for split in params["data"]["splits"]:
        # keep_default_na=False : un texte "null" ou "NaN" reste un texte
        df = pd.read_csv(interim / f"{split}_raw.csv", keep_default_na=False)
        n = len(df)

        # 1. schema : colonnes attendues
        needed = REQUIRED_COLUMNS + (["label"] if split in labeled else [])
        missing_cols = [c for c in needed if c not in df.columns]
        checks.append(make_check("schema_columns", split, missing_cols, [], not missing_cols))
        checks.append(make_check("min_rows", split, n, q["min_rows_per_split"], n >= q["min_rows_per_split"]))
        if missing_cols or n == 0:
            continue  # inutile de continuer sans les colonnes

        # 2. types et valeurs
        checks.append(make_check("id_is_integer", split, str(df["id"].dtype), "int",
                                 pd.api.types.is_integer_dtype(df["id"])))
        if split in labeled:
            bad_labels = int((~df["label"].isin([0, 1])).sum())
            checks.append(make_check("label_in_0_1", split, bad_labels, 0, bad_labels == 0))

        # 3. taux (calcules sur le brut ; le nettoyage les corrigera)
        text = df["text"].astype(str)
        missing_text = round(float((text.str.strip() == "").mean()), 4)
        duplicates = round(float(df["id"].duplicated().mean()), 4)
        outliers = round(float((text.str.len() > max_chars).mean()), 4)
        missing_img = round(float(df["img"].map(lambda p: not (raw / str(p)).exists()).mean()), 4)

        checks.append(make_check("missing_text_rate", split, missing_text,
                                 q["max_missing_text_rate"], missing_text <= q["max_missing_text_rate"], critical=False))
        checks.append(make_check("duplicate_id_rate", split, duplicates,
                                 q["max_duplicate_rate"], duplicates <= q["max_duplicate_rate"], critical=False))
        checks.append(make_check("text_outlier_rate", split, outliers,
                                 q["max_text_outlier_rate"], outliers <= q["max_text_outlier_rate"], critical=False))
        checks.append(make_check("missing_image_rate", split, missing_img,
                                 q["max_missing_image_rate"], missing_img <= q["max_missing_image_rate"]))

    enforce(checks, "validation_raw", log, Path(params["paths"]["reports_dir"]) / "validation_raw.json")


def _as_bool(series):
    """Lit une colonne True/False ecrite en CSV, sans surprise de type."""
    return series.map(lambda v: str(v).strip().lower() == "true")


def validate_processed(params):
    """Controles finaux sur data/processed : coherence inter-modalites, dimensions, fuite de donnees."""
    log = get_logger("validation", params)
    q = params["quality"]
    max_chars = params["text"]["max_chars"]
    min_side = params["image"]["min_side"]
    processed = Path(params["paths"]["processed_dir"])
    labeled = params["data"]["labeled_splits"]

    checks, frames = [], {}
    for split in params["data"]["splits"]:
        df = pd.read_csv(processed / f"{split}.csv", keep_default_na=False)
        frames[split] = df
        n = len(df)

        # 1. schema
        needed = ["id", "img_path", "text", "width", "height", "has_image", "has_text"]
        needed += ["label"] if split in labeled else []
        missing_cols = [c for c in needed if c not in df.columns]
        checks.append(make_check("schema_columns", split, missing_cols, [], not missing_cols))
        checks.append(make_check("min_rows", split, n, q["min_rows_per_split"], n >= q["min_rows_per_split"]))
        if missing_cols or n == 0:
            continue

        # 2. valeurs : id unique, labels, longueur du texte, dimensions des images
        dup = int(df["id"].duplicated().sum())
        checks.append(make_check("duplicate_ids", split, dup, 0, dup == 0))
        if split in labeled:
            bad = int((~df["label"].isin([0, 1])).sum())
            checks.append(make_check("label_in_0_1", split, bad, 0, bad == 0))
        too_long = int((df["text"].astype(str).str.len() > max_chars).sum())
        checks.append(make_check("text_max_chars", split, too_long, 0, too_long == 0))
        too_small = int((pd.concat([df["width"], df["height"]], axis=1).min(axis=1) < min_side).sum())
        checks.append(make_check("image_min_side", split, too_small, 0, too_small == 0))

        # 3. coherence inter-modalites : les marques doivent dire la verite, et tout exemple doit etre complet
        has_image, has_text = _as_bool(df["has_image"]), _as_bool(df["has_text"])
        really_exists = df["img_path"].map(lambda p: Path(str(p)).exists())
        wrong_marks = int(((has_image != really_exists) | (has_text != (df["text"].astype(str).str.strip() != ""))).sum())
        checks.append(make_check("modality_flags_truthful", split, wrong_marks, 0, wrong_marks == 0))
        complete_rate = round(float((has_image & has_text).mean()), 4)
        checks.append(make_check("modality_complete_rate", split, complete_rate,
                                 q["min_modality_complete_rate"], complete_rate >= q["min_modality_complete_rate"]))

    # 4. fuite de donnees : aucun id ni aucune image partages entre deux splits
    names = [s for s in params["data"]["splits"] if s in frames and len(frames[s])]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared_ids = len(set(frames[a]["id"]) & set(frames[b]["id"]))
            shared_imgs = len(set(frames[a]["img_path"]) & set(frames[b]["img_path"]))
            checks.append(make_check("leakage_shared_ids", f"{a}/{b}", shared_ids, 0, shared_ids == 0))
            checks.append(make_check("leakage_shared_images", f"{a}/{b}", shared_imgs, 0, shared_imgs == 0))

    enforce(checks, "validation_processed", log,
            Path(params["paths"]["reports_dir"]) / "validation_processed.json")