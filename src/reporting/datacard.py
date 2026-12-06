"""Etape 6b : fiche de donnees (data card), generee automatiquement.

Entree : configs/params.yaml (section datacard) + reports/*.json + fichier de licence du dataset
Sortie : reports/data_card.md

Les chiffres viennent des rapports du pipeline ; seul le texte descriptif (source, biais
connus) est ecrit a la main dans params.yaml. Aucune date n'est ecrite : memes donnees +
meme code = meme fiche (reproductibilite).
"""
import json
from pathlib import Path

from src.utils import get_logger

LABEL_NAMES = {"0": "non haineux", "1": "haineux"}


def _read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _license_excerpt(path, n_lines=3):
    path = Path(path)
    if not path.exists():
        return f"Fichier de licence introuvable ({path}). A completer."
    lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
    return "\n".join(f"> {line}" for line in lines[:n_lines])


def _check_summary(report):
    checks = report.get("checks", [])
    ok = sum(c["passed"] for c in checks)
    warn = sum((not c["passed"]) and (not c["critical"]) for c in checks)
    fail = sum((not c["passed"]) and c["critical"] for c in checks)
    return len(checks), ok, warn, fail


def run(params):
    log = get_logger("datacard", params)
    dc = params["datacard"]
    reports = Path(params["paths"]["reports_dir"])
    stats = _read_json(reports / "stats.json")
    cleaning = _read_json(reports / "cleaning.json")
    labeled = params["data"]["labeled_splits"]

    md = [f"# Fiche de donnees : {dc['name']}", ""]

    md += ["## Source", f"- Origine : {dc['origin']}", f"- Lien : {dc['source_url']}",
           f"- Langue des textes : {dc['language']}",
           "- Modalites : image + texte, apparies par le meme `id`", ""]

    md += ["## Licence", f"Extrait de `{dc['license_file']}` :", "", _license_excerpt(dc["license_file"]), ""]

    md += ["## Volumes", "| Split | Source | Apres nettoyage | Final (processed) |", "|---|---|---|---|"]
    for split, s in stats.items():
        f = s["funnel"]
        md.append(f"| {split} | {f['source']} | {f['after_cleaning']} | {f['processed']} |")
    md.append("")

    md += ["## Repartition des labels", "| Split | " + " | ".join(LABEL_NAMES.values()) + " |", "|---|---|---|"]
    for split in labeled:
        s = stats.get(split, {})
        counts, rates = s.get("label_counts", {}), s.get("label_rates", {})
        cells = [f"{counts.get(k, 0)} ({rates.get(k, 0):.0%})" for k in LABEL_NAMES]
        md.append(f"| {split} | " + " | ".join(cells) + " |")
    md += [f"| {sp} | pas de label | pas de label |" for sp in stats if sp not in labeled]
    md.append("")

    md += ["## Pretraitements appliques",
           "1. Ingestion : lecture des fichiers jsonl sans modification.",
           "2. Suppression des doublons sur `id` (pas sur le texte : un meme texte peut accompagner des images differentes).",
           "3. Normalisation du texte (espaces multiples, retours a la ligne) et rejet des textes vides.",
           f"4. Verification des images (lisibles, plus petit cote >= {params['image']['min_side']} px).",
           f"5. Alignement image-texte (modalites absentes {'ecartees' if params['alignment']['drop_incomplete'] else 'marquees'}).",
           ""]
    rejects = {sp: v["rows_in"] - v["rows_out"] for sp, v in cleaning.items()}
    md += ["Lignes ecartees par le nettoyage : " + ", ".join(f"{sp} = {n}" for sp, n in rejects.items()) + ".", ""]

    md += ["## Controles qualite automatiques", "| Etape | Controles | Reussis | Avertissements | Echecs critiques |", "|---|---|---|---|---|"]
    for name in ["validation_raw", "validation_processed"]:
        total, ok, warn, fail = _check_summary(_read_json(reports / f"{name}.json"))
        md.append(f"| {name} | {total} | {ok} | {warn} | {fail} |")
    md.append("")

    md += ["## Biais et limites connus"]
    train = stats.get("train", {}).get("label_rates", {})
    if train:
        minority = min(train.values())
        if minority < 0.4:
            md.append(f"- Desequilibre des classes dans le train (classe minoritaire : {minority:.0%}) : "
                      "utiliser des poids de classes et des metriques comme F1 / AUC.")
    md += [f"- {sp} : pas de labels, evaluation impossible sur ce split." for sp in stats if sp not in labeled]
    md += [f"- {b}" for b in dc["known_biases"]]
    md.append("")

    out = reports / "data_card.md"
    out.write_text("\n".join(md), encoding="utf-8")
    log.info("fiche de donnees ecrite : %s", out)