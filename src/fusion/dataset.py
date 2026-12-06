"""Dataset PyTorch (image + texte) branche sur la sortie du pipeline.

    python -m src.fusion.dataset
"""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoTokenizer

from src.utils import load_params


class MemeDataset(Dataset):
    def __init__(self, split, params):
        cfg = params["model_input"]
        path = Path(params["paths"]["processed_dir"]) / f"{split}.csv"
        self.df = pd.read_csv(path, keep_default_na=False)
        self.max_len = cfg["max_text_len"]
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["text_model"])
        self.transform = transforms.Compose([
            transforms.Resize((cfg["image_size"], cfg["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # stats ImageNet
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(row["img_path"]) as im:
            image = self.transform(im.convert("RGB"))
        tok = self.tokenizer(row["text"], padding="max_length", truncation=True,
                             max_length=self.max_len, return_tensors="pt")
        item = {
            "image": image,
            "input_ids": tok["input_ids"].squeeze(0),
            "attention_mask": tok["attention_mask"].squeeze(0),
        }
        if "label" in self.df.columns:
            item["label"] = torch.tensor(int(row["label"]), dtype=torch.long)
        return item


if __name__ == "__main__":
    ds = MemeDataset("train", load_params())
    x = ds[0]
    print(len(ds), x["image"].shape, x["input_ids"].shape, x["label"])