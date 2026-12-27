| Modele | AUROC (moy. ± e.-t.) | IC 95 % | F1 haineux | ECE | ECE (Platt) |
|---|---|---|---|---|---|
| Fusion retenue | 0.694 ± 0.004 | [0.651, 0.737] | 0.581 | 0.116 | 0.160 |
| Fusion simple | 0.675 ± 0.008 | [0.631, 0.722] | 0.562 | 0.129 | 0.167 |
| Unimodal image | 0.642 ± 0.002 | [0.590, 0.691] | 0.558 | 0.102 | 0.151 |
| Unimodal texte | 0.629 ± 0.002 | [0.582, 0.676] | 0.482 | 0.132 | 0.192 |

| Fusion retenue vs | Ecart AUROC | IC 95 % | McNemar p | Wilcoxon p |
|---|---|---|---|---|
| Unimodal image | +0.052 | [+0.017, +0.090] | 0.0798 | 0.2500 |
| Unimodal texte | +0.065 | [+0.030, +0.101] | 0.0025 | 0.2500 |
| Fusion simple | +0.019 | [+0.002, +0.036] | 0.4709 | 0.2500 |

| Sous-groupe | Valeur | n | Taux d'erreur (fusion) |
|---|---|---|---|
| classe | haineux | 250 | 0.484 |
| classe | non_haineux | 250 | 0.260 |
| unimodaux | d'accord | 327 | 0.370 |
| unimodaux | en desaccord | 173 | 0.376 |
| longueur_texte | court | 167 | 0.383 |
| longueur_texte | moyen | 166 | 0.428 |
| longueur_texte | long | 167 | 0.305 |
