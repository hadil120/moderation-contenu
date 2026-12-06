"""Etape 6a : statistiques automatiques sur les donnees preparees.

Entree : data/processed/<split>.csv + reports/ingestion.json + reports/cleaning.json
Sortie : reports/stats.json

Pour chaque split : volumes a chaque etape (tracabilite), repartition des labels,
distribution de la longueur des textes et des dimensions des images.
"""
import json
from pathlib import Path

import pandas as pd

from src.utils import get_logger, write_json


def _read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _summary(series):
    return {
        "min": float(series.min()),
        "mean": round(float(series.mean()), 2),
        "median": float(series.median()),
        "p95": float(series.quantile(0.95)),
        "max": float(series.max()),
    }


def run(params):
    log = get_logger("stats", params)
    processed = Path(params["paths"]["processed_dir"])
    reports = Path(params["paths"]["reports_dir"])
    labeled = params["data"]["labeled_splits"]
    ingestion = _read_json(reports / "ingestion.json").get("splits", {})
    cleaning = _read_json(reports / "cleaning.json")

    stats = {}
    for split in params["data"]["splits"]:
        df = pd.read_csv(processed / f"{split}.csv", keep_default_na=False)
        s = {
            "rows": len(df),
            "funnel": {  # d'ou viennent les lignes : tracabilite de bout en bout
                "source": ingestion.get(split, {}).get("rows_source"),
                "ingested": ingestion.get(split, {}).get("rows_ingested"),
                "after_cleaning": cleaning.get(split, {}).get("rows_out"),
                "processed": len(df),
            },
            "text_chars": _summary(df["text"].astype(str).str.len()),
            "image_width": _summary(df["width"]),
            "image_height": _summary(df["height"]),
        }
        if split in labeled:
            counts = df["label"].value_counts().sort_index()
            s["label_counts"] = {str(k): int(v) for k, v in counts.items()}
            s["label_rates"] = {str(k): round(float(v) / len(df), 4) for k, v in counts.items()}
        stats[split] = s
        log.info("split=%s rows=%d labels=%s text_median=%s", split, len(df),
                 s.get("label_counts", "n/a"), s["text_chars"]["median"])

    write_json(stats, reports / "stats.json")