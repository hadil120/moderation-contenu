"""Fusion multimodale intermediaire par produit element par element (align-fusion).

Entrees : caracteristiques CLIP figees (512 dimensions) de l'image et du texte.
Les encodeurs CLIP ne sont PAS dans ce module : les caracteristiques sont extraites
une seule fois (etape extract_features) puis mises en cache.

Formules (voir rapport, B.3) :
    f_i = m_i * E_img(x_i) + (1 - m_i) * a_i        (jeton d'absence appris)
    f_t = m_t * E_txt(x_t) + (1 - m_t) * a_t
    p_i = Dropout(W_i f_i + b_i),  p_t = Dropout(W_t f_t + b_t)
    z   = p_i * p_t                                  (produit element par element)
    y   = Tete(z)                                    (512 -> 256 -> 1)
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class FusionModel(nn.Module):
    def __init__(self, dim: int = 512, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.proj_img = nn.Linear(dim, dim)
        self.proj_txt = nn.Linear(dim, dim)
        self.absent_img = nn.Parameter(torch.zeros(dim))
        self.absent_txt = nn.Parameter(torch.zeros(dim))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.aux_img = nn.Linear(dim, 1)
        self.aux_txt = nn.Linear(dim, 1)

    @staticmethod
    def _mask(m: torch.Tensor | None, batch: int, ref: torch.Tensor) -> torch.Tensor:
        if m is None:
            return torch.ones(batch, 1, device=ref.device, dtype=ref.dtype)
        return m.to(ref.dtype).reshape(batch, 1)

    def forward(self, f_img, f_txt, m_img=None, m_txt=None) -> dict:
        """f_img, f_txt : (B, dim). m_img, m_txt : (B,) avec 1 = present, 0 = absent."""
        if f_img.shape != f_txt.shape or f_img.shape[-1] != self.dim:
            raise ValueError(f"formes attendues (B, {self.dim}), recu {tuple(f_img.shape)} et {tuple(f_txt.shape)}")
        b = f_img.shape[0]
        mi = self._mask(m_img, b, f_img)
        mt = self._mask(m_txt, b, f_txt)
        f_i = mi * f_img + (1 - mi) * self.absent_img
        f_t = mt * f_txt + (1 - mt) * self.absent_txt
        p_i = self.drop(self.proj_img(f_i))
        p_t = self.drop(self.proj_txt(f_t))
        z = p_i * p_t
        return {
            "logit": self.head(z).squeeze(-1),
            "logit_img": self.aux_img(p_i).squeeze(-1),
            "logit_txt": self.aux_txt(p_t).squeeze(-1),
        }


def modality_dropout_masks(batch: int, p: float = 0.1, generator: torch.Generator | None = None):
    """Avec probabilite p, masque UNE modalite (image ou texte, 50/50), jamais les deux."""
    drop = torch.rand(batch, generator=generator) < p
    pick_img = torch.rand(batch, generator=generator) < 0.5
    m_img = torch.ones(batch)
    m_txt = torch.ones(batch)
    m_img[drop & pick_img] = 0.0
    m_txt[drop & ~pick_img] = 0.0
    return m_img, m_txt


def fusion_loss(out: dict, y: torch.Tensor, pos_weight: float = 5450 / 3050, lam: float = 0.2):
    """L = l(y, yhat) + lam * [l(y, yhat_i) + l(y, yhat_t)], BCE ponderee sur la classe haineuse."""
    y = y.float()
    pw = torch.tensor(pos_weight, device=y.device)
    def bce(logit):
        return F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw)
    loss = bce(out["logit"])
    if lam > 0:
        loss = loss + lam * (bce(out["logit_img"]) + bce(out["logit_txt"]))
    return loss


if __name__ == "__main__":
    torch.manual_seed(0)
    model = FusionModel()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    f_i, f_t = torch.randn(64, 512), torch.randn(64, 512)
    y = torch.randint(0, 2, (64,))
    m_i, m_t = modality_dropout_masks(64, p=0.1)
    out = model(f_i, f_t, m_i, m_t)
    loss = fusion_loss(out, y)
    loss.backward()
    print(f"parametres entraines : {n:,}")
    print("logit :", tuple(out["logit"].shape), "| perte :", round(loss.item(), 4))