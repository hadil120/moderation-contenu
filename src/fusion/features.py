"""Stage features : caracteristiques CLIP figees (512 d), calculees une seule fois.

--fake : caracteristiques synthetiques pour la CI (aucun telechargement).
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.utils import load_params

DIM = 512


def features_dir(params):
    return Path(params["paths"]["processed_dir"]).parent / "features"


def _flags(series):
    return series.astype(str).str.lower().isin(["true", "1"]).to_numpy()


def _fake_vector(key):
    seed = int.from_bytes(
        hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big"
    )
    return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)


def _clip_encoder(name):
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(name)

    @torch.no_grad()
    def encode(paths, texts):
        images = []
        for path in paths:
            with Image.open(path) as handle:
                images.append(handle.convert("RGB"))
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(
            device
        )
        tokens = processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(device)
        # vision_model + projection : meme resultat avec transformers 4.x et 5.x
        image = model.visual_projection(
            model.vision_model(pixel_values=pixels).pooler_output
        )
        text = model.text_projection(model.text_model(**tokens).pooler_output)
        return image.cpu().numpy(), text.cpu().numpy()

    return encode


def extract_split(frame, encode, batch_size):
    image, text = [], []
    for start in range(0, len(frame), batch_size):
        part = frame.iloc[start : start + batch_size]
        batch_image, batch_text = encode(
            part["img_path"].tolist(), part["text"].astype(str).tolist()
        )
        image.append(batch_image)
        text.append(batch_text)
        print(f"  {min(start + batch_size, len(frame))}/{len(frame)}", flush=True)
    labels = (
        frame["label"].to_numpy(dtype=np.float32)
        if "label" in frame.columns
        else np.full(len(frame), -1, dtype=np.float32)
    )
    return {
        "id": frame["id"].to_numpy(dtype=np.int64),
        "image": np.concatenate(image).astype(np.float32),
        "text": np.concatenate(text).astype(np.float32),
        "has_image": _flags(frame["has_image"]),
        "has_text": _flags(frame["has_text"]),
        "label": labels,
    }


def run(params, fake=False):
    cfg = params["features"]
    if fake:

        def encode(paths, texts):
            return (
                np.stack([_fake_vector("i" + str(p)) for p in paths]),
                np.stack([_fake_vector("t" + t) for t in texts]),
            )

    else:
        encode = _clip_encoder(cfg["encoder"])
    out = features_dir(params)
    out.mkdir(parents=True, exist_ok=True)
    processed = Path(params["paths"]["processed_dir"])
    for split in ("train", "dev", "test"):
        print(f"split={split}", flush=True)
        frame = pd.read_csv(processed / f"{split}.csv", keep_default_na=False)
        np.savez(
            out / f"{split}.npz", **extract_split(frame, encode, int(cfg["batch_size"]))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    run(load_params(args.config), fake=args.fake)
