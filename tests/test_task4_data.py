"""Lot reel issu du DataLoader et sur-apprentissage jusqu'a une perte proche de zero."""
import math

import pytest
import torch

from src.alignment import align
from src.fusion import features
from src.fusion.clip_models import VARIANTS, build
from src.fusion.train_clip import load_split, make_loader, predict, train_step
from src.preprocessing import clean

CFG = {
    "hidden": 256,
    "dropout": 0.0,
    "modality_dropout": 0.0,
    "lambda_aux": 0.2,
    "gradient_clip": 1.0,
}


def real_loader(params):
    clean.run(params)
    align.run(params)
    features.run(params, fake=True)
    return make_loader(load_split(params, "train"), 4)


def test_forward_on_real_dataloader_batch(params):
    f_img, f_txt, m_img, m_txt, _ = next(iter(real_loader(params)))
    out = build("align", CFG)(f_img, f_txt, m_img, m_txt)
    assert out["logit"].shape == (4,)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_loss_goes_to_zero_on_one_batch(params, variant):
    torch.manual_seed(0)
    loader = real_loader(params)
    batch = next(iter(loader))
    model = build(variant, CFG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(80):
        train_step(variant, model, batch, optimizer, 1.0, CFG)
    probs, labels, _ = predict(model, loader)
    loss = -sum(math.log(p if y else 1 - p) for p, y in zip(probs, labels)) / len(labels)
    assert loss < 0.1
