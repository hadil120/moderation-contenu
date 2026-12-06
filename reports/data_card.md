# Fiche de donnees : Hateful Memes (version preparee)

## Source
- Origine : Meta AI (Facebook), Kiela et al., The Hateful Memes Challenge, NeurIPS 2020 (copie Kaggle)
- Lien : https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset
- Langue des textes : anglais
- Modalites : image + texte, apparies par le meme `id`

## Licence
Extrait de `data/raw/hateful_memes/LICENSE.txt` :

> Hateful Memes Dataset License Agreement
> In order to access the Hateful Memes Dataset (“HM Dataset”), you (as defined below) must first agree to the terms and restrictions contained in this LICENSE.txt file (the “Agreement”). You may not use the HM Dataset if you do not accept this Agreement. By accessing the HM Dataset, you hereby agree to the terms and restrictions contained in the Agreement. If you are agreeing to be bound by the Agreement on behalf of your employer or other entity, you represent and warrant to Facebook that you have full legal authority to bind your employer or such entity to this Agreement. If you do not have the requisite authority, you may not accept the Agreement or access the HM Dataset on behalf of your employer or other entity.
> This Agreement is effective upon the date that you first access the HM Dataset (“Effective Date”), and is entered into by and between Facebook, Inc. (“Facebook”), and you, or your employer or other entity (if you are entering into this agreement on behalf of your employer or other entity) (“Participant” or “you”).

## Volumes
| Split | Source | Apres nettoyage | Final (processed) |
|---|---|---|---|
| train | 8500 | 8500 | 8500 |
| dev | 500 | 500 | 500 |
| test | 1000 | 1000 | 1000 |

## Repartition des labels
| Split | non haineux | haineux |
|---|---|---|
| train | 5450 (64%) | 3050 (36%) |
| dev | 250 (50%) | 250 (50%) |
| test | pas de label | pas de label |

## Pretraitements appliques
1. Ingestion : lecture des fichiers jsonl sans modification.
2. Suppression des doublons sur `id` (pas sur le texte : un meme texte peut accompagner des images differentes).
3. Normalisation du texte (espaces multiples, retours a la ligne) et rejet des textes vides.
4. Verification des images (lisibles, plus petit cote >= 32 px).
5. Alignement image-texte (modalites absentes ecartees).

Lignes ecartees par le nettoyage : train = 0, dev = 0, test = 0.

## Controles qualite automatiques
| Etape | Controles | Reussis | Avertissements | Echecs critiques |
|---|---|---|---|---|
| validation_raw | 23 | 23 | 0 | 0 |
| validation_processed | 29 | 29 | 0 | 0 |

## Biais et limites connus
- Desequilibre des classes dans le train (classe minoritaire : 36%) : utiliser des poids de classes et des metriques comme F1 / AUC.
- test : pas de labels, evaluation impossible sur ce split.
- Dataset construit pour forcer l'usage des deux modalites : des contre-exemples benins partagent le texte ou l'image d'un meme haineux, donc le texte seul ou l'image seule est trompeur.
- Textes en anglais uniquement : aucune garantie sur d'autres langues.
- Les labels reflettent la definition du contenu haineux des annotateurs du dataset.
- Contenu offensant reel : a manipuler avec precaution et a ne pas redistribuer.
