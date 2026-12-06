"""Tests de qualite des donnees, sur le jeu synthetique de conftest.py."""
import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.alignment import align
from src.preprocessing import clean
from src.utils import QualityError
from src.validation.checks import validate_processed, validate_raw


def read(params, folder, name):
    return pd.read_csv(Path(params["paths"][folder]) / name, keep_default_na=False)


def save(df, params, folder, name):
    df.to_csv(Path(params["paths"][folder]) / name, index=False)


def build(params):
    """Nettoyage + alignement : produit data/processed."""
    clean.run(params)
    align.run(params)


# --- Cas nominal ---
def test_donnees_saines_passent(params):
    validate_raw(params)
    build(params)
    validate_processed(params)


# --- Schema et types ---
def test_colonne_manquante(params):
    df = read(params, "interim_dir", "train_raw.csv").drop(columns="label")
    save(df, params, "interim_dir", "train_raw.csv")
    with pytest.raises(QualityError, match="schema_columns"):
        validate_raw(params)


def test_label_invalide(params):
    df = read(params, "interim_dir", "train_raw.csv")
    df.loc[0, "label"] = 5
    save(df, params, "interim_dir", "train_raw.csv")
    with pytest.raises(QualityError, match="label_in_0_1"):
        validate_raw(params)


def test_id_non_entier(params):
    df = read(params, "interim_dir", "train_raw.csv")
    df["id"] = df["id"].astype(str) + "x"
    save(df, params, "interim_dir", "train_raw.csv")
    with pytest.raises(QualityError, match="id_is_integer"):
        validate_raw(params)


# --- Manquants, doublons, valeurs aberrantes ---
def test_image_manquante(params):
    (Path(params["paths"]["raw_dir"]) / "img" / "1.png").unlink()
    with pytest.raises(QualityError, match="missing_image_rate"):
        validate_raw(params)


def test_taux_bruts_signales(params):
    df = read(params, "interim_dir", "train_raw.csv")
    df.loc[1, "text"] = ""
    df.loc[2, "text"] = "a" * 600
    df = pd.concat([df, df.iloc[[0]]])
    save(df, params, "interim_dir", "train_raw.csv")

    validate_raw(params)  # avertissements seulement, pas d'arret

    report = json.loads((Path(params["paths"]["reports_dir"]) / "validation_raw.json").read_text(encoding="utf-8"))
    failed = {c["check"] for c in report["checks"] if not c["passed"]}
    assert failed == {"missing_text_rate", "duplicate_id_rate", "text_outlier_rate"}


def test_nettoyage_compte_les_rejets(params):
    params["quality"]["max_reject_rate"] = 1.0
    raw = Path(params["paths"]["raw_dir"])
    df = read(params, "interim_dir", "train_raw.csv")
    df.loc[1, "text"] = "   "
    (raw / "img" / "3.png").write_bytes(b"pas une image")
    Image.new("RGB", (10, 10)).save(raw / "img" / "4.png")
    df = pd.concat([df, df.iloc[[0]]])
    save(df, params, "interim_dir", "train_raw.csv")

    clean.run(params)

    report = json.loads((Path(params["paths"]["reports_dir"]) / "cleaning.json").read_text(encoding="utf-8"))
    assert report["train"]["removed_duplicate_id"] == 1
    assert report["train"]["removed_empty_text"] == 1
    assert report["train"]["removed_bad_image"] == 2
    assert report["train"]["rows_out"] == 1


def test_trop_de_rejets_arrete(params):
    (Path(params["paths"]["raw_dir"]) / "img" / "1.png").write_bytes(b"corrompu")
    with pytest.raises(QualityError, match="reject_rate"):
        clean.run(params)


def test_texte_trop_long_refuse(params):
    build(params)
    df = read(params, "processed_dir", "train.csv")
    df.loc[0, "text"] = "a" * 600
    save(df, params, "processed_dir", "train.csv")
    with pytest.raises(QualityError, match="text_max_chars"):
        validate_processed(params)


# --- Coherence inter-modalites ---
def test_image_disparue_apres_alignement(params):
    build(params)
    (Path(params["paths"]["raw_dir"]) / "img" / "1.png").unlink()
    with pytest.raises(QualityError, match="modality_flags_truthful"):
        validate_processed(params)


# --- Fuite entre splits ---
@pytest.mark.parametrize("column, check", [
    ("id", "leakage_shared_ids"),
    ("img_path", "leakage_shared_images"),
])
def test_fuite_train_dev(params, column, check):
    build(params)
    train = read(params, "processed_dir", "train.csv")
    dev = read(params, "processed_dir", "dev.csv")
    dev.loc[0, column] = train.loc[0, column]
    save(dev, params, "processed_dir", "dev.csv")
    with pytest.raises(QualityError, match=check):
        validate_processed(params)