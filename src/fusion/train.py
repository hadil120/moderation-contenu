"""Reproducible training, validation, final test, and MLflow tracking."""
import argparse
import csv
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
from statistics import mean, stdev

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.fusion.dataset import HashTokenizer, MemeDataset, collate_meme_batch
from src.fusion.models import build_model
from src.utils import load_params, write_json

VARIANTS = (
    "unimodal_image",
    "unimodal_text",
    "simple_concat",
    "cross_attention",
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _auc(labels, probabilities):
    positives = sum(label == 1 for label in labels)
    negatives = sum(label == 0 for label in labels)
    if not positives or not negatives:
        return None
    order = sorted(range(len(labels)), key=lambda index: probabilities[index])
    ranks = [0.0] * len(labels)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while (
            end < len(order)
            and probabilities[order[end]] == probabilities[order[cursor]]
        ):
            end += 1
        average_rank = ((cursor + 1) + end) / 2.0
        for position in range(cursor, end):
            ranks[order[position]] = average_rank
        cursor = end
    positive_rank_sum = sum(
        ranks[index] for index, label in enumerate(labels) if label == 1
    )
    return (positive_rank_sum - positives * (positives + 1) / 2) / (
        positives * negatives
    )


def classification_metrics(labels, probabilities):
    predictions = [int(probability >= 0.5) for probability in probabilities]
    confusion = [[0, 0], [0, 0]]
    for expected, predicted in zip(labels, predictions):
        confusion[expected][predicted] += 1
    class_f1 = []
    for label in (0, 1):
        true_positive = confusion[label][label]
        false_positive = confusion[1 - label][label]
        false_negative = confusion[label][1 - label]
        denominator = 2 * true_positive + false_positive + false_negative
        class_f1.append(2 * true_positive / denominator if denominator else 0.0)
    return {
        "accuracy": sum(a == b for a, b in zip(labels, predictions)) / len(labels),
        "macro_f1": sum(class_f1) / 2,
        "roc_auc": _auc(labels, probabilities),
        "confusion_matrix": confusion,
    }


def _evaluate(model, loader, device, criterion=None):
    model.eval()
    labels = []
    probabilities = []
    ids = []
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for batch in loader:
            inputs = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch["inputs"].items()
            }
            masks = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch["mask"].items()
            }
            logits = model(inputs, masks)
            batch_probabilities = torch.sigmoid(logits).cpu().tolist()
            probabilities.extend(float(value) for value in batch_probabilities)
            ids.extend(batch["id"])
            batch_labels = batch["label"]
            if batch_labels is not None:
                batch_labels = batch_labels.to(device)
                if criterion is not None:
                    loss = criterion(logits, batch_labels)
                    total_loss += float(loss.item()) * len(batch_labels)
                total_count += len(batch_labels)
                labels.extend(int(value) for value in batch_labels.cpu().tolist())
    metrics = classification_metrics(labels, probabilities) if labels else None
    if metrics is not None and total_count:
        metrics["loss"] = total_loss / total_count if criterion is not None else None
    return {"metrics": metrics, "probabilities": probabilities, "ids": ids}


def _training_loss(model, loader, optimizer, criterion, device, gradient_clip):
    model.train()
    total_loss = 0.0
    total_count = 0
    for batch in loader:
        if batch["label"] is None:
            raise ValueError("The training split must contain labels.")
        inputs = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch["inputs"].items()
        }
        masks = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch["mask"].items()
        }
        labels = batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs, masks)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        total_loss += float(loss.item()) * len(labels)
        total_count += len(labels)
    if total_count == 0:
        raise ValueError("The training split is empty.")
    return total_loss / total_count


def _make_optimizer(model, config):
    encoder_parameters = []
    task_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(("image_encoder.", "text_encoder.")):
            encoder_parameters.append(parameter)
        else:
            task_parameters.append(parameter)
    groups = []
    if encoder_parameters:
        groups.append(
            {
                "params": encoder_parameters,
                "lr": float(config["encoder_lr"]),
            }
        )
    if task_parameters:
        groups.append({"params": task_parameters, "lr": float(config["learning_rate"])})
    return torch.optim.AdamW(groups, weight_decay=float(config["weight_decay"]))


def _loaders(params, model_config, training_config, seed, smoke):
    model_input = params["model_input"]
    tokenizer_name = model_input.get("text_tokenizer", model_input["text_model"])
    tokenizer = HashTokenizer() if tokenizer_name == "hash" else None
    datasets = {
        split: MemeDataset(
            split,
            params,
            train=(split == "train"),
            tokenizer=tokenizer,
        )
        for split in ("train", "dev", "test")
    }
    batch_size = int(training_config["batch_size"])
    loaders = {}
    limits = (
        {"train": 16, "dev": 8, "test": 8}
        if smoke
        else {
            "train": training_config.get("max_train_samples"),
            "dev": training_config.get("max_eval_samples"),
            "test": training_config.get("max_eval_samples"),
        }
    )
    for split, dataset in datasets.items():
        limit = limits[split]
        if limit:
            dataset = Subset(dataset, range(min(len(dataset), int(limit))))
        generator = torch.Generator().manual_seed(seed)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=int(training_config.get("num_workers", 0)),
            collate_fn=collate_meme_batch,
            generator=generator,
        )
    return loaders


def _source_versions(root):
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    commit_hash = commit.stdout.strip() if commit.returncode == 0 else "unknown"
    lock_file = root / "dvc.lock"
    lock_hash = (
        hashlib.sha256(lock_file.read_bytes()).hexdigest()
        if lock_file.is_file()
        else "missing"
    )
    return commit_hash, lock_hash


def _log_parameters(config):
    for key, value in config.items():
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, sort_keys=True)
        mlflow.log_param(key, str(value)[:500])


def _run_one(variant, seed, params, model_config, train_config, loaders, device, root):
    set_seed(seed)
    model = build_model(variant, model_config).to(device)
    train_dataset = loaders["train"].dataset
    if isinstance(train_dataset, Subset):
        labels = [
            train_dataset.dataset.df.iloc[index]["label"]
            for index in train_dataset.indices
        ]
    else:
        labels = train_dataset.df["label"].tolist()
    train_labels = [int(value) for value in labels if str(value) != ""]
    positive_count = sum(train_labels)
    negative_count = len(train_labels) - positive_count
    if not positive_count or not negative_count:
        raise ValueError("Both classes must be present in the training split.")
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative_count / positive_count, device=device)
    )
    optimizer = _make_optimizer(model, train_config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=int(train_config.get("scheduler_patience", 1)),
    )
    models_dir = Path(params["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / f"{variant}_seed_{seed}.pt"
    history = []
    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    epochs = int(train_config["epochs"])
    patience = int(train_config["early_stopping_patience"])
    gradient_clip = float(train_config["gradient_clip"])

    commit_hash, data_hash = _source_versions(root)
    run_params = {
        **model_config,
        **train_config,
        "variant": variant,
        "seed": seed,
        "positive_class_weight": negative_count / positive_count,
    }
    with mlflow.start_run(run_name=f"{variant}-seed-{seed}"):
        _log_parameters(run_params)
        mlflow.set_tags(
            {
                "model_type": variant,
                "author": str(train_config.get("author", "team")),
                "git_commit": commit_hash,
                "dvc_lock_sha256": data_hash,
            }
        )
        mlflow.log_dict(
            {"model": model_config, "train": train_config},
            "config.json",
        )
        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            train_loss = _training_loss(
                model,
                loaders["train"],
                optimizer,
                criterion,
                device,
                gradient_clip,
            )
            validation = _evaluate(model, loaders["dev"], device, criterion)
            val_metrics = validation["metrics"]
            if val_metrics is None:
                raise ValueError("The validation split must contain labels.")
            val_loss = float(val_metrics["loss"])
            scheduler.step(val_loss)
            elapsed = time.perf_counter() - started
            row = {
                "model": variant,
                "seed": seed,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_roc_auc": val_metrics["roc_auc"],
                "elapsed_seconds": elapsed,
            }
            history.append(row)
            epoch_metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_metrics["macro_f1"],
                "epoch_seconds": elapsed,
                "learning_rate": optimizer.param_groups[-1]["lr"],
            }
            if val_metrics["roc_auc"] is not None:
                epoch_metrics["val_roc_auc"] = val_metrics["roc_auc"]
            mlflow.log_metrics(epoch_metrics, step=epoch)
            improved = val_metrics["macro_f1"] > best_f1 or (
                val_metrics["macro_f1"] == best_f1 and val_loss < best_loss
            )
            if improved:
                best_f1 = val_metrics["macro_f1"]
                best_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(model.state_dict(), checkpoint_path)
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        validation = _evaluate(model, loaders["dev"], device, criterion)
        # Test is evaluated exactly once, after selecting the checkpoint on validation.
        test = _evaluate(model, loaders["test"], device)
        result = {
            "variant": variant,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_validation": validation["metrics"],
            "test_metrics": test["metrics"],
            "test_predictions": [
                {"id": item_id, "probability": probability}
                for item_id, probability in zip(test["ids"], test["probabilities"])
            ],
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "checkpoint": str(checkpoint_path),
        }
        for key, value in (
            ("best_epoch", best_epoch),
            ("best_val_macro_f1", validation["metrics"]["macro_f1"]),
            ("best_val_roc_auc", validation["metrics"]["roc_auc"]),
        ):
            if value is not None:
                mlflow.log_metric(key, float(value))
        if test["metrics"] is not None:
            for key, value in test["metrics"].items():
                if isinstance(value, (int, float)) and value is not None:
                    mlflow.log_metric(f"test_{key}", float(value))
        mlflow.log_artifact(str(checkpoint_path))
        mlflow.log_dict(result, "run_result.json")
    return result, history


def _aggregate(results):
    grouped = {}
    for result in results:
        grouped.setdefault(result["variant"], []).append(result)
    summary = {}
    for variant, runs in grouped.items():
        variant_summary = {
            "seeds": [run["seed"] for run in runs],
            "test_metrics_available": any(
                run["test_metrics"] is not None for run in runs
            ),
            "parameter_count": runs[0]["parameter_count"],
            "seconds_per_epoch_mean": mean(
                row["elapsed_seconds"]
                for run in runs
                for row in run.get("history", [])
            )
            if any(run.get("history") for run in runs)
            else None,
        }
        for metric in ("macro_f1", "accuracy", "roc_auc"):
            validation_values = [
                run["best_validation"][metric]
                for run in runs
                if run["best_validation"][metric] is not None
            ]
            test_values = [
                run["test_metrics"][metric]
                for run in runs
                if run["test_metrics"] is not None
                and run["test_metrics"][metric] is not None
            ]
            variant_summary[f"validation_{metric}_mean"] = (
                mean(validation_values) if validation_values else None
            )
            variant_summary[f"validation_{metric}_std"] = (
                stdev(validation_values) if len(validation_values) > 1 else 0.0
            )
            variant_summary[f"test_{metric}_mean"] = (
                mean(test_values) if test_values else None
            )
            variant_summary[f"test_{metric}_std"] = (
                stdev(test_values) if len(test_values) > 1 else None
            )
        summary[variant] = variant_summary
    return summary


def run_training(config_path, smoke=False, selected_variant=None):
    root = Path.cwd()
    params = load_params(config_path)
    model_config = dict(params["model"])
    train_config = dict(params["train"])
    model_config["max_text_len"] = int(params["model_input"]["max_text_len"])
    if smoke:
        model_config.update(
            {
                "image_encoder": "tiny",
                "text_encoder": "tiny",
                "image_pretrained": False,
                "freeze_encoders": False,
                "text_vocab_size": HashTokenizer.vocab_size,
                "dim": 32,
                "tiny_hidden_size": 64,
                "max_text_len": 32,
                "attention_heads": 4,
                "dropout": 0.0,
                "modality_dropout": 0.0,
            }
        )
        params["model_input"]["image_size"] = 64
        params["model_input"]["max_text_len"] = 32
        params["model_input"]["text_tokenizer"] = "hash"
        smoke_tracking_db = Path(params["paths"]["logs_dir"]) / "mlflow.db"
        train_config["mlflow_tracking_uri"] = (
            f"sqlite:///{smoke_tracking_db.resolve().as_posix()}"
        )
        train_config.update(
            {
                "seeds": [int(train_config["seeds"][0])],
                "epochs": 1,
                "batch_size": 4,
                "early_stopping_patience": 1,
                "max_train_samples": 16,
                "max_eval_samples": 8,
            }
        )

    variants = [selected_variant] if selected_variant else list(VARIANTS)
    if any(variant not in VARIANTS for variant in variants):
        raise ValueError(f"Choose one of: {', '.join(VARIANTS)}")
    seeds = [int(seed) for seed in train_config["seeds"]]
    mlflow.set_tracking_uri(train_config["mlflow_tracking_uri"])
    experiment_name = train_config["mlflow_experiment"]
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        artifact_dir = Path(params["paths"]["logs_dir"]) / "mlartifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(
            experiment_name,
            artifact_location=artifact_dir.resolve().as_uri(),
        )
    mlflow.set_experiment(experiment_name)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not smoke else "cpu"
    )

    results = []
    history = []
    predictions = []
    for variant in variants:
        for seed in seeds:
            set_seed(seed)
            loaders = _loaders(params, model_config, train_config, seed, smoke)
            result, run_history = _run_one(
                variant,
                seed,
                params,
                model_config,
                train_config,
                loaders,
                device,
                root,
            )
            result["history"] = run_history
            results.append(result)
            history.extend(run_history)
            predictions.extend(
                {
                    "model": variant,
                    "seed": seed,
                    **prediction,
                }
                for prediction in result["test_predictions"]
            )

    reports_dir = Path(params["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = _aggregate(results)
    test_labeled = any(result["test_metrics"] is not None for result in results)
    metrics = {
        "primary_metric": "macro_f1",
        "selection_split": "dev",
        "test_labeled": test_labeled,
        "test_metrics_note": (
            None
            if test_labeled
            else "The Task 3 test split has no labels; test metrics cannot be computed."
        ),
        "models": summary,
        "runs": [
            {key: value for key, value in result.items() if key != "history"}
            for result in results
        ],
    }
    write_json(metrics, reports_dir / "metrics.json")
    if history:
        with (reports_dir / "training_history.csv").open(
            "w", encoding="utf-8", newline=""
        ) as history_file:
            writer = csv.DictWriter(history_file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    if predictions:
        pd.DataFrame(predictions).to_csv(
            reports_dir / "test_predictions.csv", index=False
        )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    metrics = run_training(args.config, smoke=args.smoke, selected_variant=args.variant)
    print(json.dumps(metrics["models"], indent=2))
    if not metrics["test_labeled"]:
        print(metrics["test_metrics_note"])


if __name__ == "__main__":
    main()
