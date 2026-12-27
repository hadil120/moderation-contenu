"""Stage evaluate : evaluation finale sur dev, masquage, tableau comparatif.

Le split test n'a pas de labels : seules ses predictions sont exportees.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import mlflow
import pandas as pd
import torch

from src.fusion.clip_models import MULTIMODAL, build
from src.fusion.train import classification_metrics
from src.fusion.train_clip import load_split, make_loader, predict, setup_mlflow
from src.utils import load_params, write_json

LABELS = {
    "image": ("Unimodal image", "image"),
    "text": ("Unimodal texte", "texte"),
    "concat": ("Fusion simple (concat)", "image + texte"),
    "align": ("Fusion retenue (align)", "image + texte"),
}


def scores(labels, probabilities):
    metrics = classification_metrics(labels, probabilities)
    (_, fp), (fn, tp) = metrics["confusion_matrix"]
    denominator = 2 * tp + fp + fn
    metrics["f1_hateful"] = 2 * tp / denominator if denominator else 0.0
    return metrics


def spread(values):
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def fmt(value):
    return f"{value['mean']:.3f} ± {value['std']:.3f}"


def build_table(summary):
    lines = [
        "| Modèle | Modalités | AUROC | F1 haineux | Nb paramètres | Temps / époque (s) |",
        "|---|---|---|---|---|---|",
    ]
    for variant, row in summary.items():
        name, modalities = LABELS[variant]
        lines.append(
            f"| {name} | {modalities} | {fmt(row['auroc'])} | {fmt(row['f1_hateful'])} "
            f"| {row['parameters']:,} | {row['seconds_per_epoch']:.2f} |"
        )
    lines += ["", "## Masquage d'une modalité (dev)", ""]
    lines += ["| Modèle | Les deux | Image seule | Texte seul |", "|---|---|---|---|"]
    for variant, row in summary.items():
        if variant in MULTIMODAL:
            cells = " | ".join(
                fmt(row["masking"][m]) for m in ("both", "image_only", "text_only")
            )
            lines.append(f"| {LABELS[variant][0]} | {cells} |")
    return "\n".join(lines) + "\n"


def run(params, smoke=False):
    cfg = params["clip_train"]
    setup_mlflow(params, smoke)
    models_dir = Path(params["paths"]["models_dir"])
    infos = json.loads((models_dir / "train_info.json").read_text(encoding="utf-8"))
    dev = load_split(params, "dev")
    test = load_split(params, "test")
    batch = int(cfg["batch_size"])
    runs, predictions = [], []
    for info in infos:
        variant = info["variant"]
        model = build(variant, cfg, dim=dev["image"].shape[1])
        model.load_state_dict(
            torch.load(models_dir / info["checkpoint"], map_location="cpu")
        )
        modes = (
            ("both", "image_only", "text_only") if variant in MULTIMODAL else ("both",)
        )
        result = dict(info, masking={})
        for mode in modes:
            probs, labels, aux = predict(model, make_loader(dev, batch), mode)
            metrics = scores(labels, probs)
            result["masking"][mode] = metrics["roc_auc"]
            if mode == "both":
                result["dev"] = metrics
                # diagnostic de domination : AUROC de chaque branche auxiliaire
                result["branch_auroc"] = {
                    side: scores(labels, values)["roc_auc"]
                    for side, values in aux.items()
                    if values
                }
        test_probs, _, _ = predict(model, make_loader(test, batch))
        predictions += [
            {"model": variant, "seed": info["seed"], "id": int(i), "probability": p}
            for i, p in zip(test["id"], test_probs)
        ]
        with mlflow.start_run(run_id=info["run_id"]):
            mlflow.log_metrics(
                {
                    "dev_auroc": result["dev"]["roc_auc"],
                    "dev_f1_hateful": result["dev"]["f1_hateful"],
                    "dev_macro_f1": result["dev"]["macro_f1"],
                    **{f"dev_auroc_{m}": v for m, v in result["masking"].items()},
                }
            )
            mlflow.log_dict(
                {"confusion_matrix": result["dev"]["confusion_matrix"]},
                "confusion_matrix.json",
            )
        runs.append(result)

    summary = {}
    for variant in dict.fromkeys(r["variant"] for r in runs):
        group = [r for r in runs if r["variant"] == variant]
        summary[variant] = {
            "auroc": spread([r["dev"]["roc_auc"] for r in group]),
            "f1_hateful": spread([r["dev"]["f1_hateful"] for r in group]),
            "macro_f1": spread([r["dev"]["macro_f1"] for r in group]),
            "parameters": group[0]["parameters"],
            "seconds_per_epoch": mean(r["seconds_per_epoch"] for r in group),
            "masking": {
                mode: spread([r["masking"][mode] for r in group])
                for mode in group[0]["masking"]
            },
        }
    reports = Path(params["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    write_json(
        {
            "primary_metric": "auroc",
            "selection_split": "val (10 % du train)",
            "evaluation_split": "dev",
            "test_labeled": False,
            "models": summary,
            "runs": runs,
        },
        reports / "metrics.json",
    )
    (reports / "results_table.md").write_text(build_table(summary), encoding="utf-8")
    pd.DataFrame(predictions).to_csv(reports / "test_predictions.csv", index=False)
    print(build_table(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(load_params(args.config), smoke=args.smoke)
