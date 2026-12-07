"""PyTorch input pipeline for the image/text Hateful Memes dataset."""
import hashlib
import re
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class HashTokenizer:
    """Small deterministic tokenizer used by offline smoke tests."""

    pad_token_id = 0
    vocab_size = 32768

    def __call__(self, text, truncation=True, max_length=None, **_kwargs):
        pieces = re.findall(r"\w+|[^\w\s]", str(text).lower())
        ids = [1]
        for piece in pieces:
            digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
            ids.append(3 + int.from_bytes(digest, "big") % (self.vocab_size - 3))
        ids.append(2)
        if truncation and max_length is not None:
            ids = ids[:max_length]
            if len(ids) == max_length:
                ids[-1] = 2
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class MemeDataset(Dataset):
    """Read processed rows without repeating the Task 3 preprocessing."""

    def __init__(self, split, params, train=False, tokenizer=None, transform=None):
        from torchvision import transforms

        cfg = params["model_input"]
        path = Path(params["paths"]["processed_dir"]) / f"{split}.csv"
        self.df = pd.read_csv(path, keep_default_na=False)
        self.max_len = int(cfg["max_text_len"])
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer_name = cfg.get("text_tokenizer", cfg["text_model"])
            if tokenizer_name == "hash":
                tokenizer = HashTokenizer()
            else:
                tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.tokenizer = tokenizer
        self.pad_token_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        if transform is None:
            image_transforms = []
            if train:
                image_transforms.append(
                    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)
                )
            image_transforms.extend(
                [
                    transforms.Resize((int(cfg["image_size"]), int(cfg["image_size"]))),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
                    ),
                ]
            )
            transform = transforms.Compose(image_transforms)
        self.transform = transform
        self.image_size = int(cfg["image_size"])

    @staticmethod
    def _flag(value):
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image_path = Path(str(row.get("img_path", "")))
        has_image = (
            self._flag(row["has_image"])
            if "has_image" in self.df.columns
            else image_path.is_file()
        )
        if has_image:
            if not image_path.is_file():
                raise FileNotFoundError(f"Image marked present but not found: {image_path}")
            with Image.open(image_path) as image_file:
                image = self.transform(image_file.convert("RGB"))
        else:
            image = torch.zeros(3, self.image_size, self.image_size)

        text = str(row.get("text", ""))
        has_text = (
            self._flag(row["has_text"])
            if "has_text" in self.df.columns
            else bool(text.strip())
        )
        encoded = self.tokenizer(
            text if has_text else "",
            truncation=True,
            max_length=self.max_len,
        )
        input_ids = torch.as_tensor(encoded["input_ids"], dtype=torch.long)
        attention_mask = torch.as_tensor(encoded["attention_mask"], dtype=torch.long)
        item = {
            "inputs": {
                "image": image,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            },
            "mask": {"image": has_image, "text": has_text},
            "label": (
                torch.tensor(float(row["label"]), dtype=torch.float32)
                if "label" in self.df.columns and str(row["label"]) != ""
                else None
            ),
            "id": str(row.get("id", index)),
            "pad_token_id": self.pad_token_id,
        }
        return item


def collate_meme_batch(items):
    """Stack images and pad token sequences to the longest sample in a batch."""
    pad_token_id = int(items[0].get("pad_token_id", 0))
    input_ids = [item["inputs"]["input_ids"] for item in items]
    attention_masks = [item["inputs"]["attention_mask"] for item in items]
    labels = [item["label"] for item in items]
    return {
        "inputs": {
            "image": torch.stack([item["inputs"]["image"] for item in items]),
            "input_ids": pad_sequence(
                input_ids, batch_first=True, padding_value=pad_token_id
            ),
            "attention_mask": pad_sequence(
                attention_masks, batch_first=True, padding_value=0
            ),
        },
        "mask": {
            "image": torch.tensor(
                [item["mask"]["image"] for item in items], dtype=torch.bool
            ),
            "text": torch.tensor(
                [item["mask"]["text"] for item in items], dtype=torch.bool
            ),
        },
        "label": (
            torch.stack(labels)
            if all(label is not None for label in labels)
            else None
        ),
        "id": [item["id"] for item in items],
    }


if __name__ == "__main__":
    from src.utils import load_params

    dataset = MemeDataset("train", load_params())
    sample = collate_meme_batch([dataset[0]])
    print(len(dataset), sample["inputs"]["image"].shape, sample["inputs"]["input_ids"].shape)
