"""Stage split_validation : 10 % du train, stratifie (protocole T3).

Sorties : data/processed/train_fit.csv et val.csv. dev reste l'evaluation finale.
"""

import argparse
from pathlib import Path

import pandas as pd

from src.utils import load_params


def stratified_split(frame, fraction, seed):
    val = frame.groupby("label", group_keys=False).sample(
        frac=fraction, random_state=seed
    )
    fit = frame.drop(val.index)
    return fit, val.sort_index()


def run(params):
    cfg = params["split_validation"]
    processed = Path(params["paths"]["processed_dir"])
    frame = pd.read_csv(processed / "train.csv", keep_default_na=False)
    fit, val = stratified_split(frame, float(cfg["fraction"]), int(cfg["seed"]))
    fit.to_csv(processed / "train_fit.csv", index=False)
    val.to_csv(processed / "val.csv", index=False)
    print(f"train_fit={len(fit)} val={len(val)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    run(load_params(parser.parse_args().config))
