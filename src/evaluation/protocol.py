"""T5 partie A : protocole d'evaluation rigoureux, sur les modeles deja entraines.

Aucun reentrainement : lit models/train_info.json et data/features.
Evaluation sur dev (le split test n'a pas de labels).
Les textes des erreurs restent dans logs/ (non versionne).
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from src.evaluation import metrics as M
from src.fusion.clip_models import build
from src.fusion.train_clip import load_split, make_loader, predict
from src.utils import load_params, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {
    "image": "Unimodal image",
    "text": "Unimodal texte",
    "concat": "Fusion simple",
    "align": "Fusion retenue",
}


def predictions(params, infos, dev, val):
    """Probabilites par modele et par graine : {modele: (graines, exemples)}."""
    cfg = params["clip_train"]
    models_dir = Path(params["paths"]["models_dir"])
    out = {"dev": {}, "val": {}}
    for info in sorted(infos, key=lambda i: (i["variant"], i["seed"])):
        model = build(info["variant"], cfg, dim=dev["image"].shape[1])
        model.load_state_dict(
            torch.load(models_dir / info["checkpoint"], map_location="cpu")
        )
        for split, arrays in (("dev", dev), ("val", val)):
            probs, _, _ = predict(model, make_loader(arrays, 512))
            out[split].setdefault(info["variant"], []).append(probs)
    return {s: {k: np.array(v) for k, v in d.items()} for s, d in out.items()}


def best_unimodal(infos):
    """Choisi sur val (jamais sur dev, pour ne pas biaiser la comparaison)."""
    mean_val = {
        v: np.mean([i["best_val_auroc"] for i in infos if i["variant"] == v])
        for v in ("image", "text")
    }
    return max(mean_val, key=mean_val.get)


def summarise(y, val_y, probs, boot, bins):
    models = {}
    for name, seeds in probs["dev"].items():
        per_seed = [M.auroc(y, p) for p in seeds]
        ensemble = seeds.mean(axis=0)
        pred = (ensemble >= 0.5).astype(int)
        confusion = [
            [int(((y == a) & (pred == b)).sum()) for b in (0, 1)] for a in (0, 1)
        ]
        rows, ece = M.reliability(y, ensemble, bins)
        weights = M.platt_fit(val_y, probs["val"][name].mean(axis=0))
        _, ece_platt = M.reliability(y, M.platt_apply(weights, ensemble), bins)
        models[name] = {
            "auroc_per_seed": per_seed,
            "auroc_mean": float(np.mean(per_seed)),
            "auroc_std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
            "auroc_ci95": M.interval(boot[name]),
            "ensemble": {
                "confusion_matrix": confusion,
                "per_class": M.class_report(y, pred),
                "ece": ece,
                "ece_after_platt": ece_platt,
                "reliability": rows,
            },
        }
    return models


def compare(y, probs, boot, baseline, reference="align"):
    a, b = probs["dev"][reference], probs["dev"][baseline]
    diff = boot[reference] - boot[baseline]
    return {
        "reference": reference,
        "baseline": baseline,
        "auroc_diff": float(
            np.mean([M.auroc(y, p) for p in a]) - np.mean([M.auroc(y, p) for p in b])
        ),
        "auroc_diff_ci95": M.interval(diff),
        "mcnemar_ensemble": M.mcnemar_exact(
            y, a.mean(axis=0) >= 0.5, b.mean(axis=0) >= 0.5
        ),
        "mcnemar_per_seed_p": [
            M.mcnemar_exact(y, pa >= 0.5, pb >= 0.5)["p_value"] for pa, pb in zip(a, b)
        ],
        "wilcoxon_seeds": M.wilcoxon_exact(
            [M.auroc(y, p) for p in a], [M.auroc(y, p) for p in b]
        ),
    }


def error_table(frame, y, probs):
    """Une ligne par exemple dev, avec la decision de chaque modele (ensemble)."""
    table = frame[["id", "text", "img_path"]].copy()
    table["label"] = y
    for name, seeds in probs["dev"].items():
        table[f"p_{name}"] = seeds.mean(axis=0)
    wrong = (table["p_align"] >= 0.5).astype(int) != table["label"]
    table["error"] = wrong
    table["confidence_in_error"] = np.where(wrong, (table["p_align"] - 0.5).abs(), 0.0)
    table["unimodal_disagree"] = (table["p_image"] >= 0.5) != (table["p_text"] >= 0.5)
    table["text_words"] = table["text"].astype(str).str.split().str.len()
    return table.sort_values("confidence_in_error", ascending=False)


def error_groups(table):
    length = pd.qcut(
        table["text_words"].rank(method="first"), 3, labels=["court", "moyen", "long"]
    )
    groups = {
        "classe": table["label"].map({0: "non_haineux", 1: "haineux"}),
        "unimodaux": table["unimodal_disagree"].map(
            {True: "en desaccord", False: "d'accord"}
        ),
        "longueur_texte": length,
    }
    return {
        key: {
            str(value): {"n": int(len(part)), "error_rate": float(part.mean())}
            for value, part in table["error"].groupby(series, observed=True)
        }
        for key, series in groups.items()
    }


def plots(y, probs, models, out):
    figures = {k: plt.subplots(figsize=(5, 4)) for k in ("roc", "pr", "reliability")}
    for name, seeds in probs["dev"].items():
        fpr, tpr, precision, recall = M.curves(y, seeds.mean(axis=0))
        figures["roc"][1].plot(fpr, tpr, label=NAMES[name])
        figures["pr"][1].step(recall, precision, where="post", label=NAMES[name])
        rows = models[name]["ensemble"]["reliability"]
        figures["reliability"][1].plot(
            [r["confidence"] for r in rows],
            [r["observed"] for r in rows],
            marker="o",
            label=NAMES[name],
        )
    for key in ("roc", "reliability"):
        figures[key][1].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    labels = {
        "roc": ("Taux de faux positifs", "Taux de vrais positifs"),
        "pr": ("Rappel", "Precision"),
        "reliability": ("Probabilite predite", "Frequence observee"),
    }
    for key, (figure, axis) in figures.items():
        axis.set_xlabel(labels[key][0])
        axis.set_ylabel(labels[key][1])
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(out / f"{key}.png", dpi=150)
        plt.close(figure)


def markdown(models, comparisons, groups):
    lines = [
        "| Modele | AUROC (moy. ± e.-t.) | IC 95 % | F1 haineux | ECE | ECE (Platt) |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in models.items():
        low, high = m["auroc_ci95"]
        e = m["ensemble"]
        lines.append(
            f"| {NAMES[name]} | {m['auroc_mean']:.3f} ± {m['auroc_std']:.3f} "
            f"| [{low:.3f}, {high:.3f}] | {e['per_class']['haineux']['f1']:.3f} "
            f"| {e['ece']:.3f} | {e['ece_after_platt']:.3f} |"
        )
    lines += [
        "",
        "| Fusion retenue vs | Ecart AUROC | IC 95 % | McNemar p | Wilcoxon p |",
        "|---|---|---|---|---|",
    ]
    for c in comparisons:
        low, high = c["auroc_diff_ci95"]
        lines.append(
            f"| {NAMES[c['baseline']]} | {c['auroc_diff']:+.3f} "
            f"| [{low:+.3f}, {high:+.3f}] | {c['mcnemar_ensemble']['p_value']:.4f} "
            f"| {c['wilcoxon_seeds']['p_value']:.4f} |"
        )
    lines += [
        "",
        "| Sous-groupe | Valeur | n | Taux d'erreur (fusion) |",
        "|---|---|---|---|",
    ]
    for key, values in groups.items():
        lines += [
            f"| {key} | {value} | {g['n']} | {g['error_rate']:.3f} |"
            for value, g in values.items()
        ]
    return "\n".join(lines) + "\n"


def run(params):
    cfg = params["evaluation_t5"]
    models_dir = Path(params["paths"]["models_dir"])
    infos = json.loads((models_dir / "train_info.json").read_text(encoding="utf-8"))
    dev = load_split(params, "dev")
    val = load_split(params, "train", "val.csv")
    probs = predictions(params, infos, dev, val)
    y = dev["label"].astype(int)
    boot = M.bootstrap_auroc(y, probs["dev"], int(cfg["n_bootstrap"]), int(cfg["seed"]))
    models = summarise(
        y, val["label"].astype(int), probs, boot, int(cfg["calibration_bins"])
    )
    baseline = best_unimodal(infos)
    comparisons = [compare(y, probs, boot, b) for b in ("image", "text", "concat")]

    processed = Path(params["paths"]["processed_dir"])
    frame = pd.read_csv(processed / "dev.csv", keep_default_na=False)
    frame = frame.set_index("id").loc[dev["id"]].reset_index()
    table = error_table(frame, y, probs)
    groups = error_groups(table)

    logs = Path(params["paths"]["logs_dir"]) / "t5"
    logs.mkdir(parents=True, exist_ok=True)
    table[table["error"]].to_csv(logs / "errors.csv", index=False, encoding="utf-8-sig")

    out = Path(params["paths"]["reports_dir"]) / "t5"
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        {
            "evaluation_split": "dev",
            "n_examples": int(len(y)),
            "n_bootstrap": int(cfg["n_bootstrap"]),
            "best_unimodal_on_val": baseline,
            "models": models,
            "comparisons": comparisons,
            "error_groups": groups,
        },
        out / "protocol.json",
    )
    text = markdown(models, comparisons, groups)
    (out / "protocol.md").write_text(text, encoding="utf-8")
    plots(y, probs, models, out)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    run(load_params(parser.parse_args().config))