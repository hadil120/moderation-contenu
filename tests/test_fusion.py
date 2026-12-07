import torch
import pytest

from src.alignment import align
from src.fusion.dataset import MemeDataset, collate_meme_batch
from src.fusion.models import build_model
from src.preprocessing import clean


class FakeTokenizer:
    pad_token_id = 0

    def __call__(self, text, truncation=True, max_length=None, **_kwargs):
        ids = [1] + [4 + len(token) for token in str(text).split()] + [2]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def build_processed(params):
    clean.run(params)
    align.run(params)


def tiny_config():
    return {
        "image_encoder": "tiny",
        "text_encoder": "tiny",
        "image_pretrained": False,
        "freeze_encoders": False,
        "text_vocab_size": 128,
        "tiny_hidden_size": 32,
        "max_text_len": 16,
        "dim": 32,
        "attention_heads": 4,
        "tiny_attention_heads": 4,
        "dropout": 0.0,
        "modality_dropout": 0.0,
    }


def test_dataset_pads_text_and_returns_presence_masks(params):
    build_processed(params)
    params["model_input"]["image_size"] = 8
    processed = params["paths"]["processed_dir"] + "/train.csv"
    import pandas as pd

    frame = pd.read_csv(processed)
    frame.loc[0, "text"] = "short"
    frame.loc[1, "text"] = "a considerably longer caption"
    frame.loc[2, "has_image"] = False
    frame.loc[3, "has_text"] = False
    frame.to_csv(processed, index=False)
    dataset = MemeDataset(
        "train",
        params,
        tokenizer=FakeTokenizer(),
        transform=lambda _image: torch.zeros(3, 8, 8),
    )

    batch = collate_meme_batch(
        [dataset[0], dataset[1], dataset[2], dataset[3]]
    )

    assert batch["inputs"]["image"].shape == (4, 3, 8, 8)
    assert batch["inputs"]["input_ids"].shape[1] > 3
    assert batch["mask"]["image"].tolist() == [True, True, False, True]
    assert batch["mask"]["text"].tolist() == [True, True, True, False]
    assert batch["label"].tolist() == [1.0, 0.0, 1.0, 0.0]


@pytest.mark.parametrize("missing_modality", ["image", "text"])
def test_cross_attention_handles_missing_modality(params, missing_modality):
    build_processed(params)
    params["model_input"]["image_size"] = 8
    dataset = MemeDataset(
        "train",
        params,
        tokenizer=FakeTokenizer(),
        transform=lambda _image: torch.zeros(3, 8, 8),
    )
    sample = dataset[0]
    sample["mask"][missing_modality] = False
    batch = collate_meme_batch([sample])
    model = build_model("cross_attention", tiny_config()).eval()

    logits = model(batch["inputs"], batch["mask"])

    assert logits.shape == (1,)
    assert torch.isfinite(logits).all()


def test_every_baseline_returns_one_logit_per_sample():
    config = tiny_config()
    inputs = {
        "image": torch.randn(2, 3, 16, 16),
        "input_ids": torch.tensor([[1, 4, 2], [1, 8, 2]]),
        "attention_mask": torch.ones(2, 3, dtype=torch.long),
    }
    mask = {
        "image": torch.tensor([True, True]),
        "text": torch.tensor([True, True]),
    }

    for variant in (
        "unimodal_image",
        "unimodal_text",
        "simple_concat",
        "cross_attention",
    ):
        model = build_model(variant, config).eval()
        assert model(inputs, mask).shape == (2,)


def test_freezing_pretrained_encoders_does_not_freeze_smoke_encoders():
    config = {**tiny_config(), "freeze_encoders": True}
    model = build_model("cross_attention", config)

    assert all(parameter.requires_grad for parameter in model.image_encoder.parameters())
    assert all(parameter.requires_grad for parameter in model.text_encoder.parameters())


def test_cpu_initialization_is_reproducible():
    inputs = {
        "image": torch.randn(1, 3, 16, 16),
        "input_ids": torch.tensor([[1, 4, 2]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
    }
    mask = {
        "image": torch.tensor([True]),
        "text": torch.tensor([True]),
    }
    labels = torch.tensor([1.0])

    def train_once():
        torch.manual_seed(17)
        model = build_model("cross_attention", tiny_config()).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.BCEWithLogitsLoss()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs, mask), labels)
            loss.backward()
            optimizer.step()
        model.eval()
        return model(inputs, mask)

    assert torch.equal(train_once(), train_once())


def test_fusion_model_can_overfit_a_small_batch():
    torch.manual_seed(5)
    config = tiny_config()
    model = build_model("simple_concat", config).train()
    inputs = {
        "image": torch.randn(4, 3, 16, 16),
        "input_ids": torch.tensor(
            [[1, 4, 2], [1, 8, 2], [1, 12, 2], [1, 16, 2]]
        ),
        "attention_mask": torch.ones(4, 3, dtype=torch.long),
    }
    mask = {
        "image": torch.ones(4, dtype=torch.bool),
        "text": torch.ones(4, dtype=torch.bool),
    }
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    criterion = torch.nn.BCEWithLogitsLoss()
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs, mask), labels)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_loss = criterion(model(inputs, mask), labels).item()
    assert final_loss < 0.1
