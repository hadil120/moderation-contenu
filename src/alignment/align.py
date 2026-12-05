"""Etape 4 : alignement des modalites image + texte.

Entree : data/interim/<split>_clean.csv
Sortie : data/processed/<split>.csv et reports/alignment.json

Dans Hateful Memes, image et texte sont deja apparies par la meme ligne (cle = id).
L'alignement consiste donc a construire le chemin complet de l'image, a verifier que
chaque modalite est reellement presente, et a MARQUER explicitement les absences
(colonnes has_image / has_text). Selon alignment.drop_incomplete, les exemples
incomplets sont ecartes ou conserves (avec leur marque).
"""
from pathlib import Path

import pandas as pd

from src.utils import get_logger, write_json


def run(params):
    log = get_logger("alignment", params)
    interim = Path(params["paths"]["interim_dir"])
    raw = Path(params["paths"]["raw_dir"])
    out = Path(params["paths"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    drop_incomplete = params["alignment"]["drop_incomplete"]

    report = {}
    for split in params["data"]["splits"]:
        df = pd.read_csv(interim / f"{split}_clean.csv", keep_default_na=False)
        n_in = len(df)

        df["img_path"] = df["img"].map(lambda p: (raw / str(p)).as_posix())
        df["has_image"] = df["img_path"].map(lambda p: Path(p).exists())
        df["has_text"] = df["text"].astype(str).str.strip().str.len() > 0

        complete = df["has_image"] & df["has_text"]
        n_incomplete = int((~complete).sum())
        if drop_incomplete:
            df = df[complete]

        columns = ["id", "img_path", "text"] + (["label"] if "label" in df.columns else []) \
            + ["width", "height", "has_image", "has_text"]
        df[columns].to_csv(out / f"{split}.csv", index=False, encoding="utf-8")

        report[split] = {"rows_in": n_in, "incomplete": n_incomplete, "rows_out": len(df),
                         "drop_incomplete": drop_incomplete}
        log.info("split=%s rows_in=%d incomplete=%d rows_out=%d", split, n_in, n_incomplete, len(df))

    write_json(report, Path(params["paths"]["reports_dir"]) / "alignment.json")