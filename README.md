# Prédire la pneumonie des patients en acidose sévère

**Sélection de variables et comparaison de six modèles sur l'essai BICAR-ICU**

Projet du Master Statistique et Science des Données (SSD), Université de Montpellier.
Auteurs : Marouane Daoudi, Chams-Eddine Bouaziz, Lucas Dupuy.
Encadrement : Maïlis Amico et Élodie Brunel-Piccinini.

📄 **Poster du projet : [`poster.pdf`](poster.pdf)**

---

## Contexte et question

En réanimation, la pneumonie nosocomiale prolonge le séjour et aggrave le pronostic.
L'essai randomisé **BICAR-ICU** compare le bicarbonate de sodium à l'absence de traitement
chez des patients en acidémie métabolique sévère (pH ≤ 7,20).

> **Question.** Les caractéristiques à l'admission et le bras de traitement permettent-ils
> de prédire une pneumonie dans les 28 jours ?
>
> **Hypothèse.** Le profil à l'admission prédit la pneumonie mieux que le hasard ;
> le rôle du bicarbonate est testé.

## Données

- **400 patients** de l'essai, **399 analysés** (1 exclu : rapport PaO₂/FiO₂ = 0).
- **106 pneumonies** (26,6 %) contre 293 patients sans pneumonie (73,4 %).
- **35 variables mesurées à l'admission** : traitement (1), démographie (3), admission (6),
  antécédents (12), biologie (7), score SOFA (6).
- Les mesures de suivi (J1 à J28) sont exclues des prédicteurs : elles révéleraient la réponse.

Les fichiers sources de l'essai (dossier `dataset/`) ne sont **pas** publiés dans ce dépôt.
Le tableau fusionné `df_final.csv` est fourni pour reproduire l'analyse.

## Méthodes

Six modèles sont comparés :

| Famille | Modèle | Variables |
|---|---|---|
| Régression logistique | Logistique complète | toutes (35) |
| | Logistique AIC (sélection *forward* et *backward*) | 9 |
| | Ridge sur les variables retenues par l'AIC | 9 |
| | LASSO (sélection par pénalité) | 11 |
| Analyse discriminante PLS | AD-PLS | toutes, sur 1 axe PLS |
| Forêt aléatoire | 100 arbres | toutes |

Une exploration préalable par **AFDM** (analyse factorielle des données mixtes) décrit les profils des patients.

**Évaluation identique pour tous les modèles** : validation croisée stratifiée à 5 plis.
Chaque patient est prédit par un modèle qui ne l'a pas vu (prédictions « hors plis »).
La sélection AIC et les réglages des pénalités sont refaits dans chaque pli.

- Courbes ROC, AUC, accuracy, précision et rappel, avec IC à 95 % par bootstrap.
- Écarts d'AUC entre modèles testés par bootstrap apparié (mêmes patients).

## Principaux résultats

- **Neuf variables retenues par l'AIC** (identiques en *forward* et *backward*) :
  insuffisance respiratoire chronique, ventilation invasive, abus d'alcool,
  atteinte rénale aiguë (AKIN ≥ 2), sepsis, SOFA respiratoire, SOFA hématologique,
  lactate et hypertension chronique (effet protecteur apparent).
- **Le bicarbonate de sodium n'est jamais retenu** (OR = 0,75 [0,43–1,3]).
- **Performance modeste et homogène** : AUC hors plis de 0,57 à 0,60.
  Aucun modèle ne fait significativement mieux que la logistique à 9 variables (écarts d'AUC < 0,04).
- Au seuil de 0,5, le rappel reste ≤ 20 % : prédire « sans pneumonie » pour tous donne déjà 0,73 d'accuracy.
- **Lactate** et **ventilation invasive** ressortent comme les prédicteurs les plus robustes
  (retenus par l'AIC et le LASSO, 1er et 2e en importance dans la forêt).

**Limite** : les décès précoces sont comptés « sans pneumonie ».
Un modèle de survie (risques concurrents) permettrait d'en tenir compte.

## Contenu du dépôt

| Fichier / dossier | Rôle |
|---|---|
| `poster.pdf` | Poster de présentation du projet |
| `data_preparation.py` | Fusion des fichiers sources de `dataset/` en `df_final.csv` |
| `df_final.csv` | Données fusionnées (400 patients) utilisées par l'analyse |
| `data_analysis.py` | Analyse complète : AFDM, logistiques, AIC, Ridge, LASSO, AD-PLS, forêt, validation croisée |
| `Schema_data_analysis.txt` | Guide de lecture de `data_analysis.py`, bloc par bloc (entrées, traitements, sorties) |
| `audit_donnees.md` | Audit de la qualité des données (valeurs manquantes et incohérentes) |
| `figures/` | Figures produites par `data_analysis.py` |
| `Methodes_BICAR_ICU.docx`, `Methodes_analyse_BICAR_ICU.docx` | Rédaction des méthodes |

## Reproduire l'analyse

Prérequis : Python 3 avec les bibliothèques suivantes.

```bash
pip install pandas numpy matplotlib statsmodels scikit-learn packaging
```

1. *(Facultatif, nécessite les données sources dans `dataset/`)* regénérer le tableau fusionné :
   ```bash
   python data_preparation.py
   ```
2. Lancer l'analyse, qui affiche les résultats dans le terminal et enregistre les figures numérotées dans `figures/` :
   ```bash
   python data_analysis.py
   ```

## Licence

Distribué sous licence MIT, voir [`LICENSE`](LICENSE).
