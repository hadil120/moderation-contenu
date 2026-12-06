# Moderation de contenu multimodale (image + texte)

Projet Deep Learning (binome). Detection de contenu haineux a partir de memes (image + texte),
sur le dataset Hateful Memes. Ce depot contient le pipeline de donnees automatise (DataOps).

## Structure

```
configs/params.yaml     chemins, seuils, parametres (aucune valeur codee en dur dans src/)
src/ingestion/          lecture des donnees brutes
src/validation/         controles qualite (schema, coherence, fuite de donnees)
src/preprocessing/      nettoyage (texte, images)
src/alignment/          appariement image + texte, marquage des absences
src/reporting/          statistiques et fiche de donnees
src/fusion/             reserve a la fusion multimodale (taches suivantes)
dvc.yaml / dvc.lock     definition et empreintes du pipeline
reports/                rapports generes (stats.json, data_card.md, validations)
```

## Installation

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Recuperer les donnees

Les donnees (images, CSV) ne sont pas dans Git : elles sont versionnees avec DVC.
`data/raw/hateful_memes.dvc` identifie la version exacte des donnees brutes.

```powershell
dvc remote modify storage url <ADRESSE_DU_STOCKAGE_PARTAGE>
dvc pull
```

Remplacer `<ADRESSE_DU_STOCKAGE_PARTAGE>` par l'adresse du stockage distant du binome
(dossier partage, Google Drive, S3...). Le dataset d'origine est aussi sur Kaggle
(voir `reports/data_card.md` pour la source et la licence).

## Executer le pipeline

```powershell
dvc repro
```

Reconstruit les donnees preparees (`data/processed/`) a partir des donnees brutes, avec controles
qualite automatiques. Seules les etapes impactees par un changement (code, parametres, donnees)
sont relancees. Si un controle critique echoue, le pipeline s'arrete (code de sortie non nul).

Sans DVC : `python -m src.run_pipeline` (options : `--stage <nom>`, `--sample 50`).

## Configuration

Tous les chemins et seuils sont dans `configs/params.yaml` (taille minimale des images, taux de
rejet maximal, etc.). Modifier un parametre relance uniquement les etapes qui l'utilisent.

## Rapports generes

- `reports/validation_raw.json`, `reports/validation_processed.json` : resultats des controles
- `reports/cleaning.json` : lignes ecartees par le nettoyage
- `reports/stats.json` : volumes, labels, distributions
- `reports/data_card.md` : fiche de donnees (source, licence, volumes, pretraitements, biais)

## Interface de gestion des donnees

```powershell
streamlit run src/app.py
```

Ajout, modification et suppression d'entrees (image, texte, image + texte) et export.
Cet export n'est pas encore branche sur le pipeline.