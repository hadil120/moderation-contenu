"""Baselines et fusion retenue sur caracteristiques CLIP figees.

fusion-retenue = FusionModel (align-fusion, prototype T3, non modifie).
"""

import torch
from torch import nn

from src.fusion.model import FusionModel

# nom de la variante -> tag MLflow demande par l'enonce
VARIANTS = {
    "image": "unimodal-image",
    "text": "unimodal-texte",
    "concat": "fusion-simple",
    "align": "fusion-retenue",
}
MULTIMODAL = ("concat", "align")


def _head(inputs, hidden, dropout):
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
    )


class Unimodal(nn.Module):
    def __init__(self, modality, dim, hidden, dropout):
        super().__init__()
        self.modality = modality
        self.proj = nn.Linear(dim, dim)
        self.absent = nn.Parameter(torch.zeros(dim))
        self.drop = nn.Dropout(dropout)
        self.head = _head(dim, hidden, dropout)

    def forward(self, f_img, f_txt, m_img, m_txt):
        x, m = (f_img, m_img) if self.modality == "image" else (f_txt, m_txt)
        m = m.float().unsqueeze(-1)
        x = m * x + (1 - m) * self.absent
        return {"logit": self.head(self.drop(self.proj(x))).squeeze(-1)}


class Concat(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.proj_img = nn.Linear(dim, dim)
        self.proj_txt = nn.Linear(dim, dim)
        self.absent_img = nn.Parameter(torch.zeros(dim))
        self.absent_txt = nn.Parameter(torch.zeros(dim))
        self.drop = nn.Dropout(dropout)
        self.head = _head(2 * dim, hidden, dropout)

    def forward(self, f_img, f_txt, m_img, m_txt):
        mi = m_img.float().unsqueeze(-1)
        mt = m_txt.float().unsqueeze(-1)
        p_i = self.drop(self.proj_img(mi * f_img + (1 - mi) * self.absent_img))
        p_t = self.drop(self.proj_txt(mt * f_txt + (1 - mt) * self.absent_txt))
        return {"logit": self.head(torch.cat((p_i, p_t), dim=-1)).squeeze(-1)}


def build(variant, cfg, dim=512):
    hidden, dropout = int(cfg["hidden"]), float(cfg["dropout"])
    if variant in ("image", "text"):
        return Unimodal(variant, dim, hidden, dropout)
    if variant == "concat":
        return Concat(dim, hidden, dropout)
    if variant == "align":
        return FusionModel(dim=dim, hidden=hidden, dropout=dropout)
    raise ValueError(f"variante inconnue : {variant}")
