"""Point d'entree unique du pipeline.

    python -m src.run_pipeline                    # toutes les etapes, dans l'ordre
    python -m src.run_pipeline --stage ingest     # une seule etape
    python -m src.run_pipeline --sample 50        # 50 lignes par split (pour la CI)
"""
import argparse
import sys

from src.alignment import align
from src.ingestion import hateful_memes
from src.preprocessing import clean
from src.reporting import datacard, stats
from src.utils import QualityError, get_logger, load_params
from src.validation import checks

# Ordre d'execution. Les prochaines etapes (nettoyage, alignement...) s'ajoutent ici.
STAGES = {
    "ingest": hateful_memes.run,
    "validate_raw": checks.validate_raw,
    "clean": clean.run,
    "align": align.run,
    "validate_processed": checks.validate_processed,
    "stats": stats.run,
    "datacard": datacard.run,
}


def main():
    parser = argparse.ArgumentParser(description="Pipeline de donnees (Hateful Memes)")
    parser.add_argument("--stage", choices=list(STAGES), help="executer une seule etape")
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--sample", type=int, default=None, help="lignes par split")
    args = parser.parse_args()

    params = load_params(args.config)
    if args.sample:
        params["data"]["sample_size"] = args.sample
    log = get_logger("pipeline", params)

    for name in [args.stage] if args.stage else list(STAGES):
        log.info("stage=%s start", name)
        try:
            STAGES[name](params)
        except QualityError as e:
            log.error("stage=%s ECHEC : %s", name, e)
            sys.exit(1)  # code de sortie non nul : DVC et la CI voient l'echec
        log.info("stage=%s done", name)


if __name__ == "__main__":
    main()