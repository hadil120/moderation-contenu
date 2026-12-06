"""Jeu de donnees synthetique partage par tous les tests."""
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # pour pouvoir importer src/

from src.utils import load_params  # noqa: E402


@pytest.fixture
def params(tmp_path):
    """Vrais seuils de params.yaml, mais chemins temporaires et mini-donnees."""
    p = load_params(ROOT / "configs" / "params.yaml")
    for key in ["raw_dir", "interim_dir", "processed_dir", "reports_dir", "logs_dir"]:
        p["paths"][key] = str(tmp_path / key)

    raw = Path(p["paths"]["raw_dir"])
    interim = Path(p["paths"]["interim_dir"])
    (raw / "img").mkdir(parents=True)
    interim.mkdir(parents=True)

    for start, split in [(1, "train"), (101, "dev"), (201, "test")]:
        rows = []
        for i in range(start, start + 4):
            img = f"img/{i}.png"
            Image.new("RGB", (64, 64)).save(raw / img)
            row = {"id": i, "img": img, "text": f"meme numero {i}"}
            if split in p["data"]["labeled_splits"]:
                row["label"] = i % 2
            rows.append(row)
        pd.DataFrame(rows).to_csv(interim / f"{split}_raw.csv", index=False)
    return p