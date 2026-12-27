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
pip install -r requirements.txt -r requirements-models.txt
```

## Recuperer les donnees

Les donnees sont versionnees avec DVC (remote par defaut : `gdrive`). Demander au binome
l'acces au dossier et les identifiants OAuth, puis :

```powershell
dvc remote modify --local gdrive gdrive_client_id "<ID>"
dvc remote modify --local gdrive gdrive_client_secret "<SECRET>"
dvc pull
```

Ne jamais committer `.dvc/config.local`.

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

## Entrainement multimodal (Tache 4)

```powershell
dvc repro
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Etapes ajoutees : `split_validation` (10 % du train, stratifie), `features` (CLIP ViT-B/32
fige), `train` (image seule, texte seul, concatenation, align-fusion ; 3 graines) et
`evaluate` (dev, masquage d'une modalite, tableau comparatif).

Resultats : `reports/results_table.md`, `reports/metrics.json`, `reports/training_history.csv`.
Le split `test` est sans labels : seules ses predictions sont exportees.

L'ancien entrainement (`python -m src.fusion.train`, ResNet18 + BERT, cross-attention) reste
disponible mais n'est plus dans le pipeline ; il ecrit dans les memes fichiers de resultats.
