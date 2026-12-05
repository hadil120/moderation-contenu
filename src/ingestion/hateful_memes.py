"""Etape 1 : ingestion.

Lit les fichiers jsonl de Hateful Memes (telecharges depuis Kaggle dans paths.raw_dir)
et les copie tels quels, au format CSV, dans data/interim/<split>_raw.csv.
Aucune modification des donnees ici : le brut reste fidele a la source.
"""
from pathlib import Path

import pandas as pd

from src.utils import get_logger, write_json


def run(params):
    log = get_logger("ingestion", params)
    raw = Path(params["paths"]["raw_dir"])
    out = Path(params["paths"]["interim_dir"])
    out.mkdir(parents=True, exist_ok=True)
    sample = params["data"].get("sample_size")

    stats = {}
    for split in params["data"]["splits"]:
        src = raw / f"{split}.jsonl"
        if not src.exists():
            raise FileNotFoundError(
                f"{src} introuvable. Telecharge Hateful Memes (Kaggle) dans {raw} "
                "ou lance `dvc pull`."
            )
        df = pd.read_json(src, lines=True)
        n_source = len(df)
        if sample:
            df = df.head(int(sample))
        df.to_csv(out / f"{split}_raw.csv", index=False, encoding="utf-8")
        stats[split] = {"rows_source": n_source, "rows_ingested": len(df), "columns": list(df.columns)}
        log.info("split=%s rows_source=%d rows_ingested=%d", split, n_source, len(df))

    write_json({"source": "Hateful Memes (Meta AI, Kaggle)", "splits": stats},
               Path(params["paths"]["reports_dir"]) / "ingestion.json")