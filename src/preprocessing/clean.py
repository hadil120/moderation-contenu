"""Etape 3 : nettoyage.

Entree : data/interim/<split>_raw.csv
Sortie : data/interim/<split>_clean.csv (+ colonnes width et height) et reports/cleaning.json

Le nettoyage ecarte les lignes inutilisables et COMPTE chaque rejet (observabilite).
Si trop de lignes sont ecartees (max_reject_rate), le pipeline s'arrete.
"""
from pathlib import Path

import pandas as pd
from PIL import Image

from src.utils import enforce, get_logger, make_check, write_json


def clean_text(t):
    """Espaces multiples, tabulations et retours a la ligne -> un seul espace."""
    return " ".join(str(t).split())


def inspect_image(path, min_side):
    """Renvoie (largeur, hauteur) si l'image est lisible et assez grande, sinon None."""
    try:
        with Image.open(path) as im:
            im.verify()  # detecte les fichiers corrompus
        with Image.open(path) as im:  # verify() invalide l'objet : on rouvre pour lire la taille
            width, height = im.size
    except Exception:
        return None
    return (width, height) if min(width, height) >= min_side else None


def run(params):
    log = get_logger("cleaning", params)
    interim = Path(params["paths"]["interim_dir"])
    raw = Path(params["paths"]["raw_dir"])
    min_side = params["image"]["min_side"]
    q = params["quality"]

    report, checks = {}, []
    for split in params["data"]["splits"]:
        df = pd.read_csv(interim / f"{split}_raw.csv", keep_default_na=False)
        n_in = len(df)

        # 1. doublons sur l'id (pas sur le texte : un meme texte peut accompagner des images differentes)
        df = df.drop_duplicates(subset="id", keep="first")
        removed_duplicates = n_in - len(df)

        # 2. texte : normalisation puis rejet des textes vides
        df = df.copy()
        df["text"] = df["text"].map(clean_text)
        n_before = len(df)
        df = df[df["text"].str.len() > 0]
        removed_empty_text = n_before - len(df)

        # 3. images : lisibles et de taille suffisante
        n_before = len(df)
        sizes = df["img"].map(lambda p: inspect_image(raw / str(p), min_side))
        ok = sizes.notna()
        df = df[ok].copy()
        df["width"] = sizes[ok].map(lambda s: s[0])
        df["height"] = sizes[ok].map(lambda s: s[1])
        removed_bad_image = n_before - len(df)

        n_out = len(df)
        reject_rate = round((n_in - n_out) / n_in, 4) if n_in else 0.0
        df.to_csv(interim / f"{split}_clean.csv", index=False, encoding="utf-8")

        report[split] = {
            "rows_in": n_in,
            "removed_duplicate_id": removed_duplicates,
            "removed_empty_text": removed_empty_text,
            "removed_bad_image": removed_bad_image,
            "rows_out": n_out,
            "reject_rate": reject_rate,
        }
        log.info("split=%s rows_in=%d rows_out=%d dup=%d empty_text=%d bad_image=%d reject_rate=%s",
                 split, n_in, n_out, removed_duplicates, removed_empty_text, removed_bad_image, reject_rate)

        checks.append(make_check("reject_rate", split, reject_rate, q["max_reject_rate"],
                                 reject_rate <= q["max_reject_rate"]))
        checks.append(make_check("rows_after_cleaning", split, n_out, q["min_rows_per_split"],
                                 n_out >= q["min_rows_per_split"]))

    reports = Path(params["paths"]["reports_dir"])
    write_json(report, reports / "cleaning.json")
    enforce(checks, "cleaning", log, reports / "cleaning_checks.json")