| Modèle | Modalités | AUROC | F1 haineux | Nb paramètres | Temps / époque (s) |
|---|---|---|---|---|---|
| Unimodal image | image | 0.642 ± 0.002 | 0.550 ± 0.036 | 394,753 | 0.45 |
| Unimodal texte | texte | 0.629 ± 0.002 | 0.488 ± 0.031 | 394,753 | 0.39 |
| Fusion simple (concat) | image + texte | 0.675 ± 0.008 | 0.546 ± 0.032 | 788,993 | 0.62 |
| Fusion retenue (align) | image + texte | 0.694 ± 0.004 | 0.589 ± 0.023 | 658,947 | 0.63 |

## Masquage d'une modalité (dev)

| Modèle | Les deux | Image seule | Texte seul |
|---|---|---|---|
| Fusion simple (concat) | 0.675 ± 0.008 | 0.627 ± 0.002 | 0.624 ± 0.002 |
| Fusion retenue (align) | 0.694 ± 0.004 | 0.626 ± 0.007 | 0.632 ± 0.002 |
