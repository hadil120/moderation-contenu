"""Outils communs : configuration, logs, rapports JSON, erreur de qualite."""
import json
import logging
import sys
from pathlib import Path

import yaml

DEFAULT_PARAMS = "configs/params.yaml"


class QualityError(Exception):
    """Levee quand un controle critique echoue : le pipeline s'arrete."""


def load_params(path=DEFAULT_PARAMS):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_logger(name, params=None):
    """Logger vers la console et vers logs/pipeline.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)
    if params:
        log_dir = Path(params["paths"]["logs_dir"])
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def make_check(name, split, value, threshold, passed, critical=True):
    """Un controle qualite = un dictionnaire facile a lire dans les rapports."""
    return {
        "check": name,
        "split": split,
        "value": value,
        "threshold": threshold,
        "passed": bool(passed),
        "critical": critical,
    }


def enforce(checks, stage, logger, report_path):
    """Ecrit le rapport, journalise chaque controle, et arrete si un controle critique a echoue."""
    write_json({"stage": stage, "checks": checks}, report_path)
    failed_critical = []
    for c in checks:
        msg = f"check={c['check']} split={c['split']} value={c['value']} threshold={c['threshold']}"
        if c["passed"]:
            logger.info("OK   %s", msg)
        elif c["critical"]:
            logger.error("FAIL %s", msg)
            failed_critical.append(c)
        else:
            logger.warning("WARN %s", msg)
    if failed_critical:
        names = ", ".join(f"{c['check']}[{c['split']}]" for c in failed_critical)
        raise QualityError(f"{stage} : controle(s) critique(s) en echec : {names}")