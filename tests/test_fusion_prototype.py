"""Tests du prototype de fusion (pytest). Placer ce fichier dans tests/."""
import pytest
import torch

from src.fusion.model import FusionModel, fusion_loss, modality_dropout_masks

B, D = 8, 512


@pytest.fixture
def batch():
    torch.manual_seed(0)
    return torch.randn(B, D), torch.randn(B, D), torch.randint(0, 2, (B,))


def test_output_shapes(batch):
    f_i, f_t, _ = batch
    out = FusionModel().eval()(f_i, f_t)
    assert out["logit"].shape == (B,)
    assert out["logit_img"].shape == (B,)
    assert out["logit_txt"].shape == (B,)


def test_no_nan(batch):
    f_i, f_t, y = batch
    out = FusionModel()(f_i, f_t)
    assert torch.isfinite(fusion_loss(out, y))
    for v in out.values():
        assert not torch.isnan(v).any()


def test_parameter_count_about_066_million():
    n = sum(p.numel() for p in FusionModel().parameters() if p.requires_grad)
    assert 0.65e6 < n < 0.67e6


def test_absent_token_replaces_modality(batch):
    f_i, f_t, _ = batch
    model = FusionModel().eval()
    zero = torch.zeros(B)
    masked = model(f_i, f_t, m_img=zero)
    other = model(torch.randn(B, D), f_t, m_img=zero)  # l'image est ignoree
    assert torch.allclose(masked["logit"], other["logit"], atol=1e-6)


def test_missing_modality_changes_output(batch):
    f_i, f_t, _ = batch
    model = FusionModel().eval()
    full = model(f_i, f_t)["logit"]
    no_txt = model(f_i, f_t, m_txt=torch.zeros(B))["logit"]
    assert not torch.allclose(full, no_txt)


def test_modality_dropout_never_masks_both():
    g = torch.Generator().manual_seed(1)
    m_i, m_t = modality_dropout_masks(10000, p=0.3, generator=g)
    assert ((m_i + m_t) >= 1).all()
    rate = ((m_i == 0) | (m_t == 0)).float().mean().item()
    assert 0.25 < rate < 0.35


def test_modality_dropout_zero_keeps_everything():
    m_i, m_t = modality_dropout_masks(100, p=0.0)
    assert m_i.all() and m_t.all()


def test_backward_gives_gradients(batch):
    f_i, f_t, y = batch
    model = FusionModel()
    fusion_loss(model(f_i, f_t), y).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name


def test_wrong_shape_raises():
    with pytest.raises(ValueError):
        FusionModel()(torch.randn(B, 100), torch.randn(B, 100))


def test_can_overfit_tiny_batch(batch):
    f_i, f_t, y = batch
    torch.manual_seed(0)
    model = FusionModel(dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = None
    for _ in range(150):
        opt.zero_grad()
        loss = fusion_loss(model(f_i, f_t), y)
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.5