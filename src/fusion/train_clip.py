"""Stage train : 4 modeles x 3 graines, selection sur val (AUROC), suivi MLflow.

dev et test ne sont jamais lus ici.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.fusion.clip_models import MULTIMODAL, VARIANTS, build
from src.fusion.features import features_dir
from src.fusion.model import fusion_loss, modality_dropout_masks
from src.fusion.train import _source_versions, classification_metrics, set_seed
from src.utils import load_params

KEYS = ("image", "text", "has_image", "has_text", "label")


def load_split(params, name, id_file=None):
    """Lit data/features/<name>.npz, restreint aux ids de id_file si fourni."""
    with np.load(features_dir(params) / f"{name}.npz") as data:
        arrays = {key: data[key] for key in ("id",) + KEYS}
    if id_file:
        frame = pd.read_csv(Path(params["paths"]["processed_dir"]) / id_file)
        keep = np.isin(arrays["id"], frame["id"].to_numpy())
        arrays = {key: value[keep] for key, value in arrays.items()}
    return arrays


def make_loader(arrays, batch_size, shuffle=False, seed=0):
    dataset = TensorDataset(*[torch.from_numpy(arrays[key]) for key in KEYS])
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, generator=generator
    )


@torch.no_grad()
def predict(model, loader, mode="both"):
    """mode : both, image_only (texte masque) ou text_only (image masquee)."""
    model.eval()
    probabilities, labels, aux = [], [], {"img": [], "txt": []}
    for f_img, f_txt, m_img, m_txt, y in loader:
        if mode == "image_only":
            m_txt = torch.zeros_like(m_txt)
        if mode == "text_only":
            m_img = torch.zeros_like(m_img)
        out = model(f_img, f_txt, m_img, m_txt)
        probabilities.extend(torch.sigmoid(out["logit"]).tolist())
        labels.extend(int(v) for v in y.tolist())
        for side in aux:
            if f"logit_{side}" in out:
                aux[side].extend(torch.sigmoid(out[f"logit_{side}"]).tolist())
    return probabilities, labels, aux


def train_step(variant, model, batch, optimizer, pos_weight, cfg):
    f_img, f_txt, m_img, m_txt, y = batch
    if variant in MULTIMODAL:
        drop_img, drop_txt = modality_dropout_masks(
            len(y), float(cfg["modality_dropout"])
        )
        m_img = m_img.float() * drop_img
        m_txt = m_txt.float() * drop_txt
    optimizer.zero_grad(set_to_none=True)
    out = model(f_img, f_txt, m_img, m_txt)
    if variant == "align":
        loss = fusion_loss(out, y, pos_weight=pos_weight, lam=float(cfg["lambda_aux"]))
    else:
        loss = F.binary_cross_entropy_with_logits(
            out["logit"], y, pos_weight=torch.tensor(pos_weight)
        )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["gradient_clip"]))
    optimizer.step()
    return loss.item()


def setup_mlflow(params, smoke):
    cfg = params["clip_train"]
    logs = Path(params["paths"]["logs_dir"])
    logs.mkdir(parents=True, exist_ok=True)
    uri = cfg["mlflow_tracking_uri"]
    if smoke:
        uri = f"sqlite:///{(logs / 'mlflow.db').resolve().as_posix()}"
    mlflow.set_tracking_uri(uri)
    name = cfg["mlflow_experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        artifacts = (logs / "mlartifacts").resolve()
        artifacts.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(name, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(name)


def train_one(variant, seed, params, cfg):
    set_seed(seed)
    fit = load_split(params, "train", "train_fit.csv")
    val = load_split(params, "train", "val.csv")
    fit_loader = make_loader(fit, int(cfg["batch_size"]), shuffle=True, seed=seed)
    val_loader = make_loader(val, int(cfg["batch_size"]))
    positives = float(fit["label"].sum())
    pos_weight = (len(fit["label"]) - positives) / positives
    model = build(variant, cfg, dim=fit["image"].shape[1])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=int(cfg["scheduler_patience"])
    )
    models_dir = Path(params["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = models_dir / f"{variant}_seed_{seed}.pt"
    commit, lock = _source_versions(Path.cwd())
    history, best, wait = [], -1.0, 0

    with mlflow.start_run(run_name=f"{variant}-seed-{seed}") as active:
        mlflow.log_params(
            {**cfg, "variant": variant, "seed": seed, "pos_weight": pos_weight}
        )
        mlflow.log_param("encoder", params["features"]["encoder"])
        mlflow.set_tags(
            {
                "model_type": VARIANTS[variant],
                "author": cfg["author"],
                "git_commit": commit,
                "dvc_lock_sha256": lock,
            }
        )
        mlflow.log_dict(params, "config.json")
        for epoch in range(1, int(cfg["epochs"]) + 1):
            started = time.perf_counter()
            model.train()
            total = 0.0
            for batch in fit_loader:
                loss = train_step(variant, model, batch, optimizer, pos_weight, cfg)
                total += loss * len(batch[-1])
            seconds = time.perf_counter() - started
            train_probs, train_labels, _ = predict(model, make_loader(fit, 512))
            probs, labels, _ = predict(model, val_loader)
            train_auc = classification_metrics(train_labels, train_probs)["roc_auc"]
            metrics = classification_metrics(labels, probs)
            p = torch.tensor(probs).clamp(1e-7, 1 - 1e-7)
            y = torch.tensor(labels, dtype=torch.float32)
            weights = torch.where(y == 1, torch.tensor(pos_weight), torch.tensor(1.0))
            val_loss = F.binary_cross_entropy(p, y, weight=weights).item()
            row = {
                "model": variant,
                "seed": seed,
                "epoch": epoch,
                "train_loss": total / len(fit["label"]),
                "val_loss": val_loss,
                "train_auroc": train_auc,
                "val_auroc": metrics["roc_auc"],
                "val_macro_f1": metrics["macro_f1"],
                "epoch_seconds": seconds,
                "memory_mb": psutil.Process().memory_info().rss / 1e6,
            }
            history.append(row)
            mlflow.log_metrics(
                {k: v for k, v in row.items() if k not in ("model", "seed", "epoch")},
                step=epoch,
            )
            scheduler.step(metrics["roc_auc"])
            if metrics["roc_auc"] > best:
                best, wait = metrics["roc_auc"], 0
                torch.save(model.state_dict(), checkpoint)
            else:
                wait += 1
            if wait >= int(cfg["early_stopping_patience"]):
                break
        mlflow.log_artifact(str(checkpoint))
        info = {
            "variant": variant,
            "seed": seed,
            "run_id": active.info.run_id,
            "checkpoint": checkpoint.name,
            "best_val_auroc": best,
            "parameters": sum(v.numel() for v in model.parameters()),
            "seconds_per_epoch": sum(r["epoch_seconds"] for r in history)
            / len(history),
        }
    print(f"{variant} seed={seed} val_auroc={best:.4f}")
    return info, history


def run(params, smoke=False):
    cfg = dict(params["clip_train"])
    if smoke:
        cfg.update({"seeds": [42], "epochs": 1})
    setup_mlflow(params, smoke)
    infos, history = [], []
    for variant in cfg.get("variants", list(VARIANTS)):
        for seed in cfg["seeds"]:
            info, rows = train_one(variant, int(seed), params, cfg)
            infos.append(info)
            history.extend(rows)
    models_dir = Path(params["paths"]["models_dir"])
    (models_dir / "train_info.json").write_text(
        json.dumps(infos, indent=2), encoding="utf-8"
    )
    reports = Path(params["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    with (reports / "training_history.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(load_params(args.config), smoke=args.smoke)
