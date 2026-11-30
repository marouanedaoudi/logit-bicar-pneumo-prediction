# Audit des données : valeurs manquantes et incohérentes

Fichiers contrôlés : `df_final.csv`, soit 400 patients et 39 colonnes, et les fichiers sources du dossier `dataset/`.

Aucune valeur n'a été modifiée pendant cet audit.

## Synthèse

| Problème | Patients concernés | Gravité |
|---|---|---|
| Valeurs biologiques impossibles (PaO₂/FiO₂ ou lactate ≤ 0) | 17 (18 valeurs) | Haute |
| Gaz du sang incohérents entre eux (Henderson-Hasselbalch) | 111 | Haute |
| SOFA respiratoire incohérent avec PaO₂/FiO₂ | 268 | Haute |
| SOFA rénal incohérent avec la créatinine | 273 | Haute |
| SOFA cardiovasculaire ≥ 3 sans vasopresseur | 82 | Haute |
| Pneumonie chez des patients décédés à J1 ou J2 | 27 | Haute |
| Critères d'inclusion non respectés (pH, PaCO₂) | 25 | Moyenne |
| Patients non intubés avec SOFA respiratoire ≥ 3 | 26 | Moyenne |
| Antécédents peu cohérents entre eux | 27 | Faible |

## 1. Données manquantes

- `df_final.csv` ne contient aucune case vide.
- Les fichiers d'inclusion, d'admission, de biologie, de SOFA, de randomisation et des infections nosocomiales sont complets. Chacun contient 400 identifiants uniques, sans doublon.
- Les valeurs manquantes des sources concernent uniquement le suivi. Ces colonnes sont retirées par `data_preparation.py` :
  - `KIDNEY_FAILURE.csv` : `RRT_YN_D1` à `RRT_YN_D28` sont manquants pour 139 patients.
  - `VITAL_STATUS.csv` : les valeurs manquantes augmentent de jour en jour, de 64 à J2 jusqu'à 272 à J28.
- Un seul manquant est créé par l'analyse. Le patient **376** a un rapport PaO₂/FiO₂ égal à 0. Ce zéro est recodé en manquant :
  - le patient est exclu des régressions, qui portent donc sur 399 patients ;
  - le patient est conservé dans l'AFDM après imputation.

## 2. Valeurs biologiques impossibles

Ces valeurs sont actuellement conservées dans tous les modèles.

**PaO₂/FiO₂ négatif ou nul**

| SUBJID | PaO₂/FiO₂ | SOFA respiratoire | INCL_IMV |
|---|---|---|---|
| 318 | −37 | 3 | 1 |
| 74 | −12 | 2 | 1 |
| 341 | −70 | 2 | 1 |
| 376 | 0 (recodé en manquant) | 2 | 1 |

**Lactate négatif ou nul**

- 14 patients ont un lactate ≤ 0.
- Valeurs relevées : −3,6 ; −3,3 ; −2,3 ; −2,3 ; −1,9 ; −1,5 ; −1,1 ; −0,7 ; −0,5 ; −0,3 ; −0,3 ; −0,1 ; −0,1 ; 0,0.

**PaO₂/FiO₂ très élevé**

| SUBJID | PaO₂/FiO₂ | SOFA respiratoire |
|---|---|---|
| 371 | 573 | 2 |
| 339 | 507 | 2 |

Ces valeurs sont possibles sous hyperoxie. Elles restent incohérentes avec un SOFA respiratoire de 2.

## 3. Critères d'inclusion

Ce contrôle suppose les critères de l'essai BICAR-ICU : pH ≤ 7,20, PaCO₂ ≤ 45 mmHg, bicarbonates ≤ 20 mmol/L, et SOFA ≥ 4 ou lactate ≥ 2 mmol/L.

| Critère | Hors critère | Plage observée |
|---|---|---|
| pH ≤ 7,20 | 11 | 7,06 à 7,23 |
| PaCO₂ ≤ 45 mmHg | 15 | 22 à 50 |
| Bicarbonates ≤ 20 mmol/L | 0 | 6 à 18 |
| SOFA ≥ 4 ou lactate ≥ 2 | 0 | — |

## 4. Gaz du sang incohérents entre eux

Le pH a été recalculé avec Henderson-Hasselbalch : `6,1 + log10(HCO₃⁻ / (0,03 × PaCO₂))`.

- **111 patients** ont un écart de plus de 0,1 entre le pH mesuré et le pH recalculé. Les écarts vont jusqu'à ±0,28.
- Sur des mesures réelles, l'écart attendu ne dépasse pas quelques centièmes.

## 5. Scores SOFA incohérents avec les autres variables

**SOFA respiratoire**

- Il ne correspond pas au PaO₂/FiO₂ pour **268 patients sur 400**.
- 26 patients ont un PaO₂/FiO₂ ≥ 400 et un SOFA respiratoire de 2 ou 3.
- 26 patients non intubés (`INCL_IMV = 0`) ont un SOFA respiratoire ≥ 3. Ce niveau suppose une assistance ventilatoire.

**SOFA rénal**

- Il ne correspond pas à la créatinine pour **273 patients**.
- 49 patients ont une créatinine entre 1,2 et 2 mg/dL et un SOFA rénal de 0.
- 32 patients ont une créatinine ≥ 2 mg/dL et un SOFA rénal de 0.
- `INCL_AKIN` et le SOFA rénal ne sont pas associés.

**SOFA cardiovasculaire**

- 82 patients sans vasopresseur ont un score de 3 ou 4. Ce niveau suppose des vasopresseurs.
- 3 patients sous vasopresseur ont un score de 0 ou 1.

## 6. Antécédents

- `ATCD_Cirrhosis` et `ATCD_Severe_liver_insufficiency` ne sont pas associés. 19 patients ont une insuffisance hépatique sévère sans cirrhose.
- 8 patients ont une insuffisance respiratoire chronique sans BPCO. C'est possible, mais à noter.

## 7. Cible `PNEUMONIA_YN` et décès précoces

- **Pneumonies trop précoces.** 94 patients décèdent à J1 ou J2, et 27 d'entre eux ont une pneumonie. Une pneumonie nosocomiale suppose en général plus de 48 h d'hospitalisation.
- **Risque concurrent.** Un patient décédé tôt n'a pas eu le temps de développer une pneumonie. Il est pourtant codé 0, ce qui biaise la cible.
- **Décomptes de décès à vérifier.**
  - 279 patients ont au moins une date de décès renseignée, dont 64 à J1.
  - Ce total paraît élevé. La définition des colonnes `DEATH_DATE_Dx` reste à vérifier.

## 8. Variables cohérentes

- `ADMIN_MEDICAL + ADMIN_SURGICAL = 1` pour tous les patients.
- `AGE_CLASS` concorde avec `BIRTH`. Le chevauchement sur 1958–1959 s'explique par la date d'inclusion.
- BMI (16,2 à 34,9), bicarbonates, BUN et créatinine (0,4 à 3,0) restent dans des plages plausibles.
- Les scores SOFA et `BIRTH` sont tous des entiers.
- Les variables binaires sont toutes codées en 0/1.

## 9. Recommandations

1. **Recoder les valeurs impossibles en manquantes.** Les 17 valeurs concernées sont les 3 PaO₂/FiO₂ négatifs et les 14 lactates ≤ 0, en plus du zéro déjà recodé. Ensuite, exclure les patients concernés ou imputer.
2. **Choisir entre SOFA et mesures brutes.** Les deux se contredisent souvent. Les mettre ensemble dans un modèle ajoute du bruit et de la colinéarité.
3. **Faire une analyse de sensibilité sur les décès précoces.** Par exemple, exclure les patients décédés avant 48 h. Un modèle à risques concurrents est une autre option.
4. **Signaler les 25 patients hors critères d'inclusion.** Ce sont les patients avec un pH > 7,20 ou une PaCO₂ > 45 (un patient cumule les deux). Ils peuvent aussi être exclus dans une analyse de sensibilité.
5. **Garder en tête que les données semblent simulées ou bruitées.** Les associations cliniques attendues sont souvent absentes. L'interprétation clinique des odds ratios doit donc rester prudente.
