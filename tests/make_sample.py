"""Genere un echantillon synthetique et sa configuration, pour la CI.

    python tests/make_sample.py ci_tmp

Aucune image reelle de Hateful Memes n'est publiee (licence).
"""
import json
import sys
from pathlib import Path

import yaml
from PIL import Image


def main(out_dir):
    out = Path(out_dir)
    params = yaml.safe_load(Path("configs/params.yaml").read_text(encoding="utf-8"))
    # tous les chemins sont rediriges vers out_dir
    for key in params["paths"]:
        params["paths"][key] = (out / key).as_posix()

    raw = Path(params["paths"]["raw_dir"])
    (raw / "img").mkdir(parents=True, exist_ok=True)

    for n, split in enumerate(params["data"]["splits"]):
        rows = []
        for i in range(60):
            uid = n * 1000 + i + 1  # ids differents d'un split a l'autre
            img = f"img/{uid}.png"
            Image.new("RGB", (64, 64), (i * 4, n * 80, 100)).save(raw / img)
            row = {"id": uid, "img": img, "text": f"synthetic meme {uid}"}
            if split in params["data"]["labeled_splits"]:
                row["label"] = i % 2
            rows.append(json.dumps(row))
        (raw / f"{split}.jsonl").write_text("\n".join(rows), encoding="utf-8")

    config = out / "params.yaml"
    config.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    print(f"Echantillon et configuration ecrits dans {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ci_tmp")