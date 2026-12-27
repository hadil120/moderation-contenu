"""Tests de la Tache 4 (caracteristiques CLIP, align-fusion, split de validation)."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.fusion.clip_models import VARIANTS, build
from src.fusion.split import stratified_split
from src.fusion.train_clip import make_loader, predict, train_step

CFG = {
    "hidden": 256,
    "dropout": 0.0,
    "modality_dropout": 0.0,
    "lambda_aux": 0.2,
    "gradient_clip": 1.0,
}


def arrays(n=8, dim=512):
    rng = np.random.default_rng(0)
    return {
        "image": rng.standard_normal((n, dim)).astype(np.float32),
        "text": rng.standard_normal((n, dim)).astype(np.float32),
        "has_image": np.ones(n, dtype=bool),
        "has_text": np.ones(n, dtype=bool),
        "label": (np.arange(n) % 2).astype(np.float32),
    }


def test_split_is_stratified_disjoint_and_reproducible():
    frame = pd.DataFrame({"id": range(100), "label": [0] * 70 + [1] * 30})
    fit, val = stratified_split(frame, 0.1, 42)
    assert set(fit["id"]).isdisjoint(val["id"])
    assert len(fit) + len(val) == 100
    assert val["label"].sum() == 3
    assert stratified_split(frame, 0.1, 42)[1]["id"].tolist() == val["id"].tolist()


def test_retained_fusion_matches_task3_size():
    assert sum(p.numel() for p in build("align", CFG).parameters()) == 658_947


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("mode", ["both", "image_only", "text_only"])
def test_dataloader_batch_and_missing_modality(variant, mode):
    torch.manual_seed(0)
    probs, labels, _ = predict(build(variant, CFG), make_loader(arrays(), 4), mode)
    assert len(probs) == len(labels) == 8
    assert np.isfinite(probs).all()


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_can_overfit_one_batch(variant):
    torch.manual_seed(0)
    model = build(variant, CFG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = next(iter(make_loader(arrays(), 8)))
    model.train()
    for _ in range(60):
        train_step(variant, model, batch, optimizer, 1.0, CFG)
    probs, labels, _ = predict(model, make_loader(arrays(), 8))
    assert [int(p >= 0.5) for p in probs] == labels


def test_same_seed_same_result():
    def once():
        torch.manual_seed(7)
        model = build("align", CFG)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = next(iter(make_loader(arrays(), 8)))
        for _ in range(3):
            train_step(
                "align", model, batch, optimizer, 1.0, {**CFG, "modality_dropout": 0.1}
            )
        return predict(model, make_loader(arrays(), 8))[0]

    assert once() == once()
