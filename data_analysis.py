"""Prédire la pneumonie à partir des données disponibles à l'inclusion.

1. Lire le CSV et décrire les profils des patients avec l'AFDM.
2. Préparer les patients analysables et ajuster la logistique classique.
3. Chercher un modèle plus court avec l'AIC, par ajouts puis par retraits.
4. Ajuster Ridge sur les sélections AIC et LASSO sur toutes les covariables.
5. Ajuster l'ADPLS et la forêt aléatoire.
6. Comparer les prédictions hors entraînement et enregistrer les figures.
"""
# %% Imports
# ###########################################################################
# IMPORTS
# ###########################################################################

from pathlib import Path

import matplotlib

# Le moteur Agg produit les PNG sans ouvrir de fenêtres.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter
import numpy as np
import pandas as pd
import statsmodels.api as sm
from packaging.version import Version
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
import shap
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import PerfectSeparationError

# %% Configuration des figures
# ###########################################################################
# FIGURES | Harmoniser le style et conserver l'ordre de création
# ###########################################################################

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": "#1f3342",
    "axes.labelcolor": "#1f3342",
    "axes.edgecolor": "#9eabb5",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlepad": 12,
    "axes.labelpad": 8,
    "xtick.color": "#435866",
    "ytick.color": "#435866",
    "figure.titlesize": 15,
    "figure.titleweight": "bold",
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#dbe4eb",
})

dossier_figures = Path(__file__).with_name("figures")
figures_a_enregistrer = []


def formater_axe_log(ax):
    """Affiche l'axe x logarithmique en nombres simples (0.5, 1, 2) sans puissances de 10."""
    ax.set_xscale("log")
    # Graduations lisibles à 1, 2 et 5 de chaque décade, sans étiquettes secondaires.
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda valeur, _: f"{valeur:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def creer_figure(nom_fichier, *dimensions, **options):
    """Crée une figure et note son nom dans l'ordre du script."""
    figure, axes = plt.subplots(*dimensions, layout="constrained", **options)
    figures_a_enregistrer.append((nom_fichier, figure))
    return figure, axes


def enregistrer_figures():
    """Exporte les figures en PNG numérotés, puis libère leur mémoire."""
    dossier_figures.mkdir(exist_ok=True)
    for numero, (nom_fichier, figure) in enumerate(figures_a_enregistrer, 1):
        chemin = dossier_figures / f"{numero:02d}_{nom_fichier}.png"
        figure.savefig(chemin, dpi=180, facecolor="white")
        plt.close(figure)
        print(f"[Figures] {chemin.name}", flush=True)

# %% 1. Exploration par AFDM
# ###########################################################################
# 1. AFDM | Décrire les profils des patients à l'inclusion
# ###########################################################################

# Huit mesures numériques sur lesquelles calculer des corrélations.
AFDM_entree_colonnes_quantitatives = [
    "BMI",
    "INCL_LAB_arterial_pH",
    "INCL_LAB_PaO2toFiO2_ratio",
    "INCL_LAB_PaCO2",
    "INCL_LAB_serum_bicar",
    "INCL_LAB_serum_lactate",
    "INCL_LAB_serum_creatinine",
    "INCL_LAB_blood_urea_nitrogen",
]


def afdm_inclusion(AFDM_entree_donnees):
    """Construit les axes à partir des caractéristiques disponibles à l'inclusion."""
    print(f"[AFDM] Préparation des données de {len(AFDM_entree_donnees)} patients.", flush=True)
    # L'identifiant relie les coordonnées calculées à la ligne du patient.
    identifiants = AFDM_entree_donnees["SUBJID"]
    if identifiants.isna().any() or not identifiants.is_unique:
        raise ValueError("L'AFDM nécessite un identifiant unique par patient.")

    # Sélection des colonnes actives : elles seules construisent les axes.
    # AGE_CLASS décrit l'âge à l'inclusion. BIRTH correspond à l'année de naissance.
    # Le bras, les dates calendaires et les mesures de suivi restent hors des axes.
    AFDM_entree_colonnes_qualitatives = [
        "AGE_CLASS",
        "SEX",
        "INCL_SEPSIS_YN",
        "INCL_AKIN",
        "INCL_IMV",
        "INCL_Vasopressor_support",
        "ADMIN_MEDICAL",  # ADMIN_SURGICAL est son complément dans ce jeu de données.
        "Acidaemia_reason_admin",
    ]
    # Inclure les antécédents et les composantes SOFA du jour d'inclusion.
    AFDM_entree_colonnes_qualitatives += [
        col for col in AFDM_entree_donnees
        if col.startswith("ATCD_") or (col.startswith("SOFA_") and col.endswith("_H0"))
    ]
    # Arrêter si une mesure censée être numérique contient un texte inattendu.
    AFDM_entree_quantitatives = AFDM_entree_donnees[AFDM_entree_colonnes_quantitatives].apply(
        pd.to_numeric, errors="raise"
    )
    # Une valeur infinie ne peut entrer dans le calcul d'une moyenne ou d'un axe.
    AFDM_entree_quantitatives = AFDM_entree_quantitatives.replace([np.inf, -np.inf], np.nan)
    # Seul le rapport PaO2/FiO2 nul est recodé. Les valeurs négatives sont conservées.
    ratio_nul = AFDM_entree_quantitatives["INCL_LAB_PaO2toFiO2_ratio"].eq(0)
    if ratio_nul.any():
        print(f"INCL_LAB_PaO2toFiO2_ratio : {ratio_nul.sum()} valeurs nulles traitées comme manquantes.")
        AFDM_entree_quantitatives.loc[ratio_nul, "INCL_LAB_PaO2toFiO2_ratio"] = np.nan

    # Les codes comme 0 et 1 représentent ici des catégories sans distance numérique.
    AFDM_entree_qualitatives = AFDM_entree_donnees[AFDM_entree_colonnes_qualitatives].astype("string")
    manquantes = pd.concat([AFDM_entree_quantitatives.isna().sum(), AFDM_entree_qualitatives.isna().sum()])
    # Le terminal ne détaille que les colonnes qui nécessitent une imputation.
    if manquantes.gt(0).any():
        print("Valeurs manquantes avant imputation (médiane ou mode)")
        print(manquantes[manquantes.gt(0)].to_string())

    # Une colonne constante ou entièrement vide ne distingue aucun patient.
    quantitatives_actives = AFDM_entree_quantitatives.nunique().gt(1)
    qualitatives_actives = AFDM_entree_qualitatives.nunique().gt(1)
    # Réunir les deux masques pour présenter une seule liste d'exclusions.
    actives = pd.concat([quantitatives_actives, qualitatives_actives])
    if not actives.all():
        print("Variables sans variation écartées :", ", ".join(actives.index[~actives]))
    # Appliquer le masque à chaque tableau en gardant l'ordre de ses colonnes.
    AFDM_entree_quantitatives = AFDM_entree_quantitatives.loc[:, quantitatives_actives]
    AFDM_entree_qualitatives = AFDM_entree_qualitatives.loc[:, qualitatives_actives]
    if AFDM_entree_quantitatives.empty or AFDM_entree_qualitatives.empty:
        raise ValueError("L'AFDM nécessite des variables quantitatives et qualitatives non constantes.")

    # L'AFDM conserve les patients grâce à l'imputation avant standardisation.
    AFDM_entree_quantitatives = AFDM_entree_quantitatives.fillna(AFDM_entree_quantitatives.median())
    # Calculer les paramètres de centrage et réduction sur les données imputées.
    moyennes = AFDM_entree_quantitatives.mean()
    ecarts_types = AFDM_entree_quantitatives.std(ddof=0)
    AFDM_entree_quantitatives = (
        AFDM_entree_quantitatives - moyennes
    ) / ecarts_types
    # Une catégorie manquante reçoit la modalité la plus fréquente de sa colonne.
    AFDM_entree_qualitatives = AFDM_entree_qualitatives.fillna(AFDM_entree_qualitatives.mode().iloc[0])

    # Une indicatrice vaut 1 quand le patient appartient à la modalité et 0 sinon.
    # On retire sa fréquence et on divise par la racine carrée de cette fréquence.
    print(
        f"[AFDM] Mise en forme de {AFDM_entree_quantitatives.shape[1]} variables quantitatives "
        f"et {AFDM_entree_qualitatives.shape[1]} variables qualitatives.",
        flush=True,
    )
    # Un bloc numérique a une colonne. Un bloc qualitatif a une colonne par modalité.
    AFDM_entree_blocs = {col: AFDM_entree_quantitatives[[col]].to_numpy() for col in AFDM_entree_quantitatives}
    for col in AFDM_entree_qualitatives:
        AFDM_entree_indicatrices = pd.get_dummies(AFDM_entree_qualitatives[col], dtype=float)
        # La moyenne d'une indicatrice 0/1 donne la proportion de patients concernés.
        AFDM_entree_frequences = AFDM_entree_indicatrices.mean()
        AFDM_entree_blocs[col] = (
            (AFDM_entree_indicatrices - AFDM_entree_frequences) / np.sqrt(AFDM_entree_frequences)
        ).to_numpy()

    # Placer les blocs côte à côte sans changer l'ordre des patients.
    AFDM_entree_matrice = np.column_stack(list(AFDM_entree_blocs.values()))
    # La décomposition donne les axes. La valeur propre est le carré de la
    # valeur singulière divisé par le nombre de patients.
    print("[AFDM] Calcul des axes factoriels, des coordonnées et des contributions.", flush=True)

    #### debut execution de l'AFDM 
    _, AFDM_sortie_valeurs_singulieres, AFDM_sortie_vecteurs = np.linalg.svd(AFDM_entree_matrice, full_matrices=False)
    #### fin execution de l'AFDM 


    AFDM_sortie_valeurs_propres = AFDM_sortie_valeurs_singulieres**2 / len(AFDM_entree_donnees)
    # Chaque axe porte un nom et sa fraction de l'inertie totale en pourcentage.
    AFDM_sortie_axes = pd.Index([f"Dim {i + 1}" for i in range(len(AFDM_sortie_valeurs_propres))])
    AFDM_sortie_inertie = pd.DataFrame({
        "Valeur propre": AFDM_sortie_valeurs_propres,
        "Inertie (%)": 100 * AFDM_sortie_valeurs_propres / AFDM_sortie_valeurs_propres.sum(),
    }, index=AFDM_sortie_axes)

    # Pour les graphiques, projeter chaque patient sur les deux premiers axes.
    deux_premiers_axes = AFDM_sortie_axes[:2]
    AFDM_sortie_coordonnees = pd.DataFrame(
        AFDM_entree_matrice @ AFDM_sortie_vecteurs[:2].T,
        index=pd.Index(identifiants, name="SUBJID"),
        columns=deux_premiers_axes,
    )
    # Additionner les contributions des modalités d'une même variable.
    contributions_par_variable = {}
    debut = 0
    for col, bloc in AFDM_entree_blocs.items():
        # Isoler les poids des colonnes appartenant à la même variable.
        fin = debut + bloc.shape[1]
        poids = AFDM_sortie_vecteurs[:2, debut:fin]
        contributions_par_variable[col] = 100 * (poids ** 2).sum(axis=1)
        # Le bloc suivant commence juste après celui qui vient d'être analysé.
        debut = fin
    AFDM_sortie_contributions = pd.DataFrame.from_dict(
        contributions_par_variable, orient="index", columns=deux_premiers_axes,
    )
    # Les coordonnées standardisées servent à calculer les corrélations aux axes.
    print("[AFDM] Préparation du cercle des corrélations et du biplot.", flush=True)
    AFDM_sortie_scores_standardises = AFDM_sortie_coordonnees / np.sqrt(AFDM_sortie_valeurs_propres[:2])
    # Le produit moyen de deux colonnes standardisées donne leur corrélation.
    AFDM_sortie_correlations = pd.DataFrame(
        AFDM_entree_quantitatives.to_numpy().T @ AFDM_sortie_scores_standardises.to_numpy()
        / len(AFDM_entree_donnees),
        index=AFDM_entree_quantitatives.columns,
        columns=deux_premiers_axes,
    )
    # Les figures sont préparées ici et enregistrées à la fin du script.
    afficher_plans(
        AFDM_sortie_inertie, AFDM_sortie_scores_standardises,
        AFDM_sortie_correlations, AFDM_entree_qualitatives,
    )
    print("[AFDM] Analyse terminée.", flush=True)
    return AFDM_sortie_inertie, AFDM_sortie_coordonnees, AFDM_sortie_contributions


def afficher_plans(
    AFDM_sortie_inertie, AFDM_sortie_scores_standardises,
    AFDM_sortie_correlations, AFDM_entree_qualitatives,
):

    # Réduire la longueur des étiquettes en conservant les noms dans les données.
    libelles = {
        "INCL_LAB_arterial_pH": "pH artériel",
        "INCL_LAB_PaO2toFiO2_ratio": "PaO₂/FiO₂",
        "INCL_LAB_PaCO2": "PaCO₂",
        "INCL_LAB_serum_bicar": "Bicarbonates",
        "INCL_LAB_serum_lactate": "Lactate",
        "INCL_LAB_serum_creatinine": "Créatinine",
        "INCL_LAB_blood_urea_nitrogen": "Azote uréique",
    }
    # Les deux figures affichent les mêmes axes. Le cercle représente les
    # variables quantitatives et le biplot ajoute les patients et des modalités.
    for biplot in (False, True):
        # Utiliser la même unité horizontale et verticale pour lire les distances.
        nom_fichier = "afdm_biplot" if biplot else "afdm_cercle_correlations"
        _, ax = creer_figure(nom_fichier, figsize=(10, 8))
        ax.axhline(0, color="0.8", linewidth=0.8)
        ax.axvline(0, color="0.8", linewidth=0.8)
        ax.set_aspect("equal", adjustable="box")
        # L'étiquette de chaque axe indique sa part d'inertie.
        for nom_axe, fixer_libelle in zip(AFDM_sortie_scores_standardises.columns, (ax.set_xlabel, ax.set_ylabel)):
            fixer_libelle(f'{nom_axe} ({AFDM_sortie_inertie.loc[nom_axe, "Inertie (%)"]:.2f} %)')

        # Dans le cercle, la longueur des flèches reste sur l'échelle des corrélations.
        echelle = 1
        if biplot:
            ax.set_title("Biplot de l’AFDM à l’inclusion")
            # Tous les patients sont représentés, même ceux dont une valeur a été imputée.
            ax.scatter(*AFDM_sortie_scores_standardises.to_numpy().T, s=16, alpha=0.35, color="0.35",
                       label=f"Patients (n={len(AFDM_sortie_scores_standardises)})")
            # Le même facteur agrandit toutes les flèches pour la lisibilité.
            echelle = 0.8 * np.abs(AFDM_sortie_scores_standardises.to_numpy()).max()
            AFDM_sortie_modalites = []
            for col in AFDM_entree_qualitatives:
                groupes = AFDM_sortie_scores_standardises.groupby(AFDM_entree_qualitatives[col].to_numpy())
                # Placer chaque modalité au centre des patients de ce groupe.
                centres = groupes.mean()
                poids = groupes.size() / len(AFDM_sortie_scores_standardises)
                # Le classement combine fréquence et distance au centre du plan.
                impact = poids * centres.pow(2).sum(axis=1)
                for modalite, centre in centres.iterrows():
                    AFDM_sortie_modalites.append(
                        (impact[modalite], f"{col}={modalite}", centre.to_numpy())
                    )
            # Retenir six étiquettes pour éviter de surcharger le plan.
            AFDM_sortie_modalites.sort(key=lambda item: item[0], reverse=True)
            for rang, (_, nom, (x, y)) in enumerate(AFDM_sortie_modalites[:6]):
                ax.scatter(x, y, marker="D", s=24, color="#ad5100", zorder=4,
                           label="Modalités les plus contributives" if rang == 0 else None)
                ax.annotate(nom, (x, y), xytext=(5, -10), textcoords="offset points",
                            fontsize=8, color="#853f00")
            ax.plot([], [], color="#185c98", label=f"Flèches quantitatives (×{echelle:.1f})")
            ax.legend(loc="upper right", fontsize=8)
            ax.margins(0.18)
        else:
            ax.set_title("Cercle des corrélations — AFDM à l’inclusion")
            ax.add_patch(plt.Circle((0, 0), 1, fill=False, edgecolor="0.45"))
            ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1))

        # Une flèche part de l'origine et se termine aux coordonnées de la variable.
        for col, (x, y) in (AFDM_sortie_correlations * echelle).iterrows():
            ax.annotate("", (x, y), xytext=(0, 0),
                        arrowprops={"arrowstyle": "->", "color": "#185c98"})
            ax.annotate(libelles.get(col, col), (x, y), xytext=(5, 4),
                        textcoords="offset points", fontsize=9, color="#185c98")

# ----- Exécution : lire le CSV préparé et afficher le résumé de l'AFDM -----
AFDM_entree_chemin_csv = Path(__file__).with_name("df_final.csv")
# Le CSV est lu une seule fois. Les modèles réutilisent cette table.
AFDM_entree_donnees = pd.read_csv(AFDM_entree_chemin_csv)
AFDM_sortie_inertie, AFDM_sortie_coordonnees, AFDM_sortie_contributions = afdm_inclusion(
    AFDM_entree_donnees
)
print(f"AFDM à l'inclusion sur {len(AFDM_sortie_coordonnees)} patients")
print(AFDM_sortie_inertie.head(5).round(2).to_string())
# Montrer les cinq variables les plus contributives de chaque axe affiché.
for axe in AFDM_sortie_contributions:
    print(f"Principales contributions à {axe} (%)")
    print(AFDM_sortie_contributions[axe].nlargest(5).round(2).to_string())

# %% 2. Régression logistique classique
# ###########################################################################
# 2. MODÈLE CLASSIQUE | Préparer les covariables et estimer les OR ajustés
# ###########################################################################

def preparer_donnees_logistiques(LOGISTIQUE_entree_donnees):
    """Construit la matrice commune dans les unités d'origine des modèles."""
    print("[Régression logistique] Préparation de la cible PNEUMONIA_YN et des covariables.", flush=True)

    # y vaut 1 pour la classe positive. X contient les mesures disponibles à
    # l'inclusion et le bras randomisé. Les colonnes de suivi restent hors de X.
    LOGISTIQUE_entree_cible = "PNEUMONIA_YN"
    LOGISTIQUE_entree_covariables_binaires = [
        "ARM_NUM",
        "SEX",
        "INCL_IMV",
        "INCL_SEPSIS_YN",
        "INCL_AKIN",
        "INCL_Vasopressor_support",
        "ADMIN_MEDICAL",  # ADMIN_SURGICAL est son complément dans ce fichier.
        *[col for col in LOGISTIQUE_entree_donnees if col.startswith("ATCD_")],
    ]
    # Vérifier le codage de la cible de la même façon que les prédicteurs binaires.
    LOGISTIQUE_entree_colonnes_binaires = [
        LOGISTIQUE_entree_cible, *LOGISTIQUE_entree_covariables_binaires,
    ]
    # Les scores SOFA sont traités par point dans les modèles prédictifs.
    LOGISTIQUE_entree_covariables_numeriques = [
        "BIRTH",
        *AFDM_entree_colonnes_quantitatives,
        *[
            col for col in LOGISTIQUE_entree_donnees
            if col.startswith("SOFA_") and col.endswith("_H0")
        ],
    ]
    # BIRTH conserve la variation par année de naissance. L'âge exact
    # à l'inclusion nécessiterait aussi l'année de randomisation.
    LOGISTIQUE_entree_colonnes = [
        *LOGISTIQUE_entree_colonnes_binaires,
        *LOGISTIQUE_entree_covariables_numeriques,
        "Acidaemia_reason_admin",
    ]
    # Construire le tableau de travail avec les seules colonnes requises.
    LOGISTIQUE_entree_table = LOGISTIQUE_entree_donnees[LOGISTIQUE_entree_colonnes].apply(
        pd.to_numeric, errors="raise"
    )

    # Les cellules vides seront traitées ensuite. Les autres doivent valoir 0 ou 1.
    for col in LOGISTIQUE_entree_colonnes_binaires:
        if not LOGISTIQUE_entree_table[col].dropna().isin([0, 1]).all():
            raise ValueError(f"{col} doit être codée en 0/1.")

    # Comme dans l'AFDM, le zéro du rapport PaO2/FiO2 est traité comme manquant.
    # Pour les modèles, dropna() garde les cas complets. L'AFDM les imputait.
    LOGISTIQUE_entree_table.loc[
        LOGISTIQUE_entree_table["INCL_LAB_PaO2toFiO2_ratio"].eq(0),
        "INCL_LAB_PaO2toFiO2_ratio",
    ] = np.nan
    LOGISTIQUE_entree_table = LOGISTIQUE_entree_table.replace([np.inf, -np.inf], np.nan).dropna()
    # Extraire y après le filtrage commun pour que ses lignes correspondent à X.
    LOGISTIQUE_entree_y = LOGISTIQUE_entree_table[LOGISTIQUE_entree_cible]
    if LOGISTIQUE_entree_y.nunique() != 2:
        raise ValueError("Les cas complets doivent contenir des pneumonies et des non-cas.")

    # L'IMC s'interprète par 5 points. Le motif d'acidémie devient une colonne
    # par modalité, avec le premier code observé comme référence (1 dans ce CSV).
    LOGISTIQUE_entree_X = LOGISTIQUE_entree_table.drop(columns=LOGISTIQUE_entree_cible)
    # pop retire la colonne BMI au moment où sa version par 5 points est ajoutée.
    LOGISTIQUE_entree_X["BMI_par_5"] = LOGISTIQUE_entree_X.pop("BMI") / 5
    # Retirer une modalité de référence pour éviter une redondance avec la constante.
    LOGISTIQUE_entree_X = pd.get_dummies(
        LOGISTIQUE_entree_X, columns=["Acidaemia_reason_admin"], drop_first=True, dtype=float
    ).astype(float)
    # La mise à l'échelle est laissée à chaque ajustement et à chaque pli.
    return LOGISTIQUE_entree_X, LOGISTIQUE_entree_y

def regression_logistique_classique(
    LOGISTIQUE_entree_X, LOGISTIQUE_entree_y, *, LOGISTIQUE_entree_effectif_total,
):
    """Ajuste le modèle classique sur des covariables centrées et réduites."""

    # Standardiser les prédicteurs avant l'ajustement, puis ajouter la constante.
    # La cible reste en 0/1 et la constante reste à 1. Une sélection AIC vide
    # peut conduire à un modèle qui ne contient que cette constante.
    LOGISTIQUE_entree_echelles = pd.Series(dtype=float)
    LOGISTIQUE_entree_X_standardise = LOGISTIQUE_entree_X
    # StandardScaler a besoin d'au moins une covariable à transformer.
    if LOGISTIQUE_entree_X.shape[1]:
        LOGISTIQUE_entree_standardisation = StandardScaler().set_output(transform="pandas")
        LOGISTIQUE_entree_X_standardise = LOGISTIQUE_entree_standardisation.fit_transform(
            LOGISTIQUE_entree_X
        )
        # Conserver les écarts-types avec les noms des covariables pour les OR.
        LOGISTIQUE_entree_echelles = pd.Series(
            LOGISTIQUE_entree_standardisation.scale_, index=LOGISTIQUE_entree_X.columns
        )
    # Une colonne de 1 permet d'estimer le niveau de base du modèle.
    LOGISTIQUE_entree_X_standardise = sm.add_constant(
        LOGISTIQUE_entree_X_standardise, has_constant="add"
    )
    # Une dépendance exacte entre les colonnes empêche d'estimer tous les coefficients.
    if (
        np.linalg.matrix_rank(LOGISTIQUE_entree_X_standardise.to_numpy())
        < LOGISTIQUE_entree_X_standardise.shape[1]
    ):
        raise ValueError("Une covariable logistique est constante ou redondante.")

    print(
        f"[Régression logistique] Ajustement après standardisation sur {len(LOGISTIQUE_entree_y)} patients, "
        f"dont {int(LOGISTIQUE_entree_y.sum())} avec pneumonie.",
        flush=True,
    )
    # Ajuster la logistique classique par maximum de vraisemblance.
    LOGISTIQUE_sortie_modele = sm.Logit(
        LOGISTIQUE_entree_y, LOGISTIQUE_entree_X_standardise
    ).fit(disp=False)
    if not LOGISTIQUE_sortie_modele.mle_retvals["converged"]:
        raise RuntimeError("La régression logistique n'a pas convergé.")

    print(
        "[Régression logistique] Modèle convergé. Calcul des OR ajustés et des intervalles de confiance.",
        flush=True,
    )
    # Diviser les coefficients et leurs bornes par les écarts-types de X,
    # puis les exponentier pour lire les OR et les IC dans les unités de X.
    # Les p-values testent les mêmes coefficients nuls sur les deux échelles.
    LOGISTIQUE_sortie_coefs = LOGISTIQUE_sortie_modele.params.drop("const")
    # Extraire l'intervalle du coefficient sur l'échelle du log des odds.
    LOGISTIQUE_sortie_ic_coefs = LOGISTIQUE_sortie_modele.conf_int(alpha=0.05).drop("const")
    LOGISTIQUE_sortie_or_ajustes = pd.DataFrame({
        "OR ajusté": np.exp(LOGISTIQUE_sortie_coefs / LOGISTIQUE_entree_echelles),
        "IC 95 % bas": np.exp(LOGISTIQUE_sortie_ic_coefs.iloc[:, 0] / LOGISTIQUE_entree_echelles),
        "IC 95 % haut": np.exp(LOGISTIQUE_sortie_ic_coefs.iloc[:, 1] / LOGISTIQUE_entree_echelles),
        "p-value": LOGISTIQUE_sortie_modele.pvalues.drop("const"),
    })
    # Tous les modèles partagent cette cohorte de cas complets.
    LOGISTIQUE_sortie_effectifs = {
        "analyses": len(LOGISTIQUE_entree_y),
        "pneumonies": int(LOGISTIQUE_entree_y.sum()),
        "exclus": LOGISTIQUE_entree_effectif_total - len(LOGISTIQUE_entree_y),
    }
    print("[Régression logistique] Analyse terminée.", flush=True)
    return LOGISTIQUE_sortie_modele, LOGISTIQUE_sortie_or_ajustes, LOGISTIQUE_sortie_effectifs

def afficher_forest_plot(
    LOGISTIQUE_sortie_or_ajustes, *,
    titre="Régression logistique classique — pneumonie",
    nom_fichier="or_logistique_classique_complete",
):

    # Un point par terme, son IC de Wald à 95 % et sa p-value sur la droite.
    # La ligne verticale à OR = 1 donne la référence pour chaque terme.
    LOGISTIQUE_sortie_or, LOGISTIQUE_sortie_ic_bas, LOGISTIQUE_sortie_ic_haut = (
        LOGISTIQUE_sortie_or_ajustes.iloc[:, :3].to_numpy().T
    )
    hauteur = max(4.8, 2 + 0.28 * len(LOGISTIQUE_sortie_or_ajustes))
    _, LOGISTIQUE_sortie_axes_forest = creer_figure(nom_fichier, figsize=(10.5, hauteur))
    # Matplotlib attend les distances entre l'OR et chaque borne de l'intervalle.
    LOGISTIQUE_sortie_axes_forest.errorbar(
        LOGISTIQUE_sortie_or, LOGISTIQUE_sortie_or_ajustes.index,
        xerr=[LOGISTIQUE_sortie_or - LOGISTIQUE_sortie_ic_bas,
              LOGISTIQUE_sortie_ic_haut - LOGISTIQUE_sortie_or],
        fmt="o", markersize=4, capsize=2, color="#185c98",
    )
    LOGISTIQUE_sortie_axes_forest.axvline(1, linestyle="--", color="0.45")
    LOGISTIQUE_sortie_axes_forest.set(
        title=titre,
        xlabel="Odds ratio ajusté (IC à 95 %)",
    )
    formater_axe_log(LOGISTIQUE_sortie_axes_forest)
    LOGISTIQUE_sortie_axes_forest.invert_yaxis()
    LOGISTIQUE_sortie_axes_forest.grid(axis="y", color="#e3eaf0", linewidth=0.7)
    LOGISTIQUE_sortie_axes_forest.set_axisbelow(True)
    LOGISTIQUE_sortie_axes_forest.text(
        1.02, 1.01, "p-value", transform=LOGISTIQUE_sortie_axes_forest.transAxes,
        fontweight="bold",
    )
    # Aligner la p-value sur la ligne du point et de sa barre d'intervalle.
    for position, p_value in enumerate(LOGISTIQUE_sortie_or_ajustes["p-value"]):
        LOGISTIQUE_sortie_axes_forest.text(
            1.02, position, f"{p_value:.3g}", va="center",
            transform=LOGISTIQUE_sortie_axes_forest.get_yaxis_transform(),
        )

# ----- Exécution : préparer X et y une seule fois, puis ajuster le modèle complet -----
LOGISTIQUE_entree_donnees = AFDM_entree_donnees
# Le tableau préparé sert aussi aux sélections et aux modèles qui suivent.
LOGISTIQUE_entree_X, LOGISTIQUE_entree_y = preparer_donnees_logistiques(LOGISTIQUE_entree_donnees)
(
    LOGISTIQUE_sortie_modele,
    LOGISTIQUE_sortie_or_ajustes,
    LOGISTIQUE_sortie_effectifs,
) = regression_logistique_classique(
    LOGISTIQUE_entree_X, LOGISTIQUE_entree_y,
    LOGISTIQUE_entree_effectif_total=len(LOGISTIQUE_entree_donnees),
)
print("\nRégression logistique multivariable de PNEUMONIA_YN")
print(
    f"{LOGISTIQUE_sortie_effectifs['analyses']} patients analysés, "
    f"{LOGISTIQUE_sortie_effectifs['pneumonies']} pneumonies, "
    f"{LOGISTIQUE_sortie_effectifs['exclus']} patients exclus pour données manquantes."
)
print(LOGISTIQUE_sortie_or_ajustes.to_string(float_format=lambda valeur: f"{valeur:.3g}"))
afficher_forest_plot(LOGISTIQUE_sortie_or_ajustes)

# %% 3. Sélection forward et backward par AIC
# ###########################################################################
# 3. SÉLECTION AIC | Comparer des modèles sur les mêmes patients
# ###########################################################################

def selection_stepwise_aic(LOGISTIQUE_entree_modele_complet, *, direction, afficher=True):
    """Sélection gloutonne par AIC sur les patients du modèle complet."""

    if direction not in ("forward", "backward"):
        raise ValueError("La direction doit être forward ou backward.")
    # Repartir de la matrice standardisée du Logit, constante comprise.
    LOGISTIQUE_entree_X = LOGISTIQUE_entree_modele_complet.model.data.orig_exog
    LOGISTIQUE_entree_y = LOGISTIQUE_entree_modele_complet.model.endog
    # Le motif d'acidémie entre ou sort en bloc avec toutes ses indicatrices.
    LOGISTIQUE_entree_blocs = {}
    for col in LOGISTIQUE_entree_X.columns.drop("const"):
        bloc = "Acidaemia_reason_admin" if col.startswith("Acidaemia_reason_admin_") else col
        LOGISTIQUE_entree_blocs.setdefault(bloc, []).append(col)

    def colonnes(blocs):
        # Restituer les colonnes dans leur ordre initial, y compris les indicatrices.
        noms = []
        for bloc, indicatrices in LOGISTIQUE_entree_blocs.items():
            if bloc in blocs:
                noms.extend(indicatrices)
        return noms

    def ajuster(blocs):
        # Un ajustement impossible ne doit pas gagner la comparaison.
        try:
            modele = sm.Logit(
                LOGISTIQUE_entree_y, LOGISTIQUE_entree_X[["const", *colonnes(blocs)]]
            ).fit(disp=False, warn_convergence=False)
        except (np.linalg.LinAlgError, PerfectSeparationError):
            return np.inf
        # Attribuer un score inutilisable si l'algorithme n'a pas convergé.
        return modele.aic if modele.mle_retvals["converged"] else np.inf

    forward = direction == "forward"
    # Point de départ : une constante en forward, toutes les variables en backward.
    if forward:
        LOGISTIQUE_sortie_blocs = set()
        LOGISTIQUE_sortie_aic = ajuster(LOGISTIQUE_sortie_blocs)
        action, depart = "Ajout", "Constante seule"
    else:
        LOGISTIQUE_sortie_blocs = set(LOGISTIQUE_entree_blocs)
        LOGISTIQUE_sortie_aic = LOGISTIQUE_entree_modele_complet.aic
        action, depart = "Retrait", "Modèle complet"
    # La première ligne du graphique correspond au modèle avant tout changement.
    LOGISTIQUE_sortie_historique = [(depart, LOGISTIQUE_sortie_aic)]
    if afficher:
        print(f"\n[Stepwise {direction}] AIC de départ = {LOGISTIQUE_sortie_aic:.3f}", flush=True)
    # À chaque tour, essayer un seul changement et garder le meilleur AIC.
    while True:
        # Tester les blocs absents en forward et les blocs présents en backward.
        if forward:
            blocs_a_tester = LOGISTIQUE_entree_blocs.keys() - LOGISTIQUE_sortie_blocs
        else:
            blocs_a_tester = LOGISTIQUE_sortie_blocs
        # Réinitialiser la comparaison des candidats à chaque étape.
        meilleur_aic = np.inf
        meilleur_bloc = None
        meilleurs_blocs = None
        # Le tri départage de façon reproductible deux AIC identiques.
        for bloc in sorted(blocs_a_tester):
            if forward:
                blocs_candidats = LOGISTIQUE_sortie_blocs | {bloc}
            else:
                blocs_candidats = LOGISTIQUE_sortie_blocs - {bloc}
            # Ajuster le candidat avant de décider si ce changement est préférable.
            aic_candidat = ajuster(blocs_candidats)
            if aic_candidat < meilleur_aic:
                meilleur_aic = aic_candidat
                meilleur_bloc = bloc
                meilleurs_blocs = blocs_candidats

        # Arrêter dès qu'aucun ajout ou retrait n'améliore l'AIC.
        if meilleur_bloc is None or meilleur_aic >= LOGISTIQUE_sortie_aic - 1e-8:
            break
        # Enregistrer uniquement le changement accepté et repartir de ce modèle.
        LOGISTIQUE_sortie_blocs = meilleurs_blocs
        LOGISTIQUE_sortie_aic = meilleur_aic
        LOGISTIQUE_sortie_historique.append((f"{action} {meilleur_bloc}", LOGISTIQUE_sortie_aic))
        if afficher:
            print(f"  {action} {meilleur_bloc} — AIC = {LOGISTIQUE_sortie_aic:.3f}", flush=True)

    # Les colonnes servent au réajustement. L'historique sert au graphique.
    return colonnes(LOGISTIQUE_sortie_blocs), LOGISTIQUE_sortie_historique


def afficher_evolution_aic(LOGISTIQUE_sortie_historiques_aic):
    """Affiche les étapes retenues, dans l'ordre de la sélection."""
    # Adapter la hauteur au parcours le plus long et partager l'échelle d'AIC.
    nb_etapes = max(len(historique) for historique in LOGISTIQUE_sortie_historiques_aic.values())
    figure, axes = creer_figure(
        "parcours_selection_aic", 1, 2, figsize=(15, max(5, 0.31 * nb_etapes)), sharex=True,
    )
    figure.suptitle("Évolution de l’AIC pendant la sélection des variables")

    for ax, direction in zip(axes, ("forward", "backward")):
        # Séparer les noms des changements et les scores à placer sur le graphique.
        libelles, valeurs_aic = zip(*LOGISTIQUE_sortie_historiques_aic[direction])
        etapes = np.arange(len(libelles))
        couleur = "#185c98" if direction == "forward" else "#08796b"
        ax.plot(valeurs_aic, etapes, marker="o", markersize=4, color=couleur)
        ax.set_yticks(etapes, [f"{i}. {libelle}" for i, libelle in enumerate(libelles)])
        # Lire du modèle de départ en haut au dernier modèle en bas.
        ax.invert_yaxis()
        ax.set(title=direction.capitalize(), xlabel="AIC", xmargin=0.14)
        ax.grid(axis="x", alpha=0.25)
        # Inscrire le score près du point pour pouvoir lire la baisse exacte.
        for etape, aic in zip(etapes, valeurs_aic):
            ax.annotate(f"{aic:.2f}", (aic, etape), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8)


# ----- Exécution : sélectionner les blocs puis réajuster un Logit classique -----
# Les IC et les p-values imprimés ne tiennent pas compte de la sélection préalable.
LOGISTIQUE_sortie_modeles_stepwise = {}
LOGISTIQUE_sortie_historiques_aic = {}
LOGISTIQUE_sortie_tables_stepwise = {}
for direction in ("forward", "backward"):
    LOGISTIQUE_sortie_colonnes, LOGISTIQUE_sortie_historiques_aic[direction] = selection_stepwise_aic(
        LOGISTIQUE_sortie_modele, direction=direction,
    )
    # Réajuster dans les unités de X pour récupérer les OR et leurs IC.
    LOGISTIQUE_sortie_modele_stepwise, LOGISTIQUE_sortie_or_stepwise, _ = (
        regression_logistique_classique(
            LOGISTIQUE_entree_X[LOGISTIQUE_sortie_colonnes], LOGISTIQUE_entree_y,
            LOGISTIQUE_entree_effectif_total=len(LOGISTIQUE_entree_donnees),
        )
    )
    # Stocker les résultats par direction pour les comparatifs de la section suivante.
    LOGISTIQUE_sortie_modeles_stepwise[direction] = LOGISTIQUE_sortie_modele_stepwise
    LOGISTIQUE_sortie_tables_stepwise[direction] = LOGISTIQUE_sortie_or_stepwise
    print(f"Régression classique après sélection {direction} — AIC = {LOGISTIQUE_sortie_modele_stepwise.aic:.3f}")
    if LOGISTIQUE_sortie_or_stepwise.empty:
        print("Modèle avec constante seule.")
    else:
        print(LOGISTIQUE_sortie_or_stepwise.to_string(float_format=lambda valeur: f"{valeur:.3g}"))

afficher_evolution_aic(LOGISTIQUE_sortie_historiques_aic)

# %% 4. Régressions Ridge et LASSO
# ###########################################################################
# 4. RIDGE ET LASSO | Régler la pénalité et comparer les OR
# ###########################################################################

def _creer_estimateur_logistique(*, penalite, **parametres):

    # Depuis scikit-learn 1.8, l1_ratio et C remplacent penalty.
    if Version(sklearn_version).release[:2] < (1, 8):
        return LogisticRegression(penalty=penalite, **parametres)
    # Sur les versions récentes, C infini désactive la pénalité.
    if penalite is None:
        return LogisticRegression(C=np.inf, **parametres)
    # Sur ces versions, l1_ratio = 1 donne LASSO et l1_ratio = 0 donne Ridge.
    return LogisticRegression(l1_ratio=float(penalite == "l1"), **parametres)


def regression_logistique_ridge(LOGISTIQUE_entree_X, LOGISTIQUE_entree_y, *, afficher=True):
    """Ajuste Ridge, qui réduit les coefficients avec une pénalité L2."""
    if afficher:
        print("[Régression logistique] Ajustement du modèle Ridge.", flush=True)
    # Le StandardScaler du pipeline apprend les échelles dans chaque pli.
    LOGISTIQUE_entree_pipeline = make_pipeline(
        StandardScaler(),
        _creer_estimateur_logistique(
            penalite="l2", solver="lbfgs", max_iter=15000, random_state=42,
        ),
    )
    # Tester 11 valeurs de C. Un C plus petit correspond à une pénalité plus forte.
    # Le meilleur C minimise la log loss moyenne sur les cinq plis internes.
    LOGISTIQUE_sortie_recherche = GridSearchCV(
        LOGISTIQUE_entree_pipeline,
        {"logisticregression__C": np.logspace(-3, 2, 11)},
        scoring="neg_log_loss",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=43),
        error_score="raise",
    )
    # GridSearchCV réajuste automatiquement le meilleur pipeline sur toute l'entrée.
    return LOGISTIQUE_sortie_recherche.fit(LOGISTIQUE_entree_X, LOGISTIQUE_entree_y)


def regression_logistique_lasso(LOGISTIQUE_entree_X, LOGISTIQUE_entree_y):
    """Ajuste LASSO, dont la pénalité L1 peut annuler des coefficients."""
    print("[Régression logistique] Ajustement du modèle LASSO.", flush=True)
    # Même protocole de validation que Ridge, avec la pénalité L1.
    # Cette pénalité peut ramener certains coefficients exactement à zéro.
    LOGISTIQUE_entree_pipeline = make_pipeline(
        StandardScaler(),
        _creer_estimateur_logistique(
            penalite="l1", solver="saga", max_iter=15000, random_state=42,
        ),
    )
    # La log loss est stockée avec un signe négatif pour que le score se maximise.
    LOGISTIQUE_sortie_recherche = GridSearchCV(
        LOGISTIQUE_entree_pipeline,
        {"logisticregression__C": np.logspace(-3, 2, 11)},
        scoring="neg_log_loss",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=43),
        error_score="raise",
    )
    return LOGISTIQUE_sortie_recherche.fit(LOGISTIQUE_entree_X, LOGISTIQUE_entree_y)

def afficher_validation_penalisation(LOGISTIQUE_sortie_modeles_penalises):
    """Trace la log loss de la recherche finale sur les plis internes."""

    _, axes = creer_figure(
        "validation_penalisation_ridge_lasso",
        1, len(LOGISTIQUE_sortie_modeles_penalises), figsize=(15, 5), sharey=True,
    )
    for ax, (nom, recherche) in zip(axes, LOGISTIQUE_sortie_modeles_penalises.items()):
        # cv_results_ contient un score moyen et un écart-type pour chaque C testé.
        resultats = recherche.cv_results_
        lambdas = 1 / np.asarray(resultats["param_logisticregression__C"], dtype=float)
        # La grille est construite en C. Trier son inverse pour tracer lambda.
        ordre = np.argsort(lambdas)
        log_loss = -resultats["mean_test_score"]
        # Les barres montrent la dispersion entre plis, en écart-type.
        ecart_type = resultats["std_test_score"]
        ax.errorbar(
            lambdas[ordre], log_loss[ordre], yerr=ecart_type[ordre],
            marker="o", markersize=4, capsize=3, label="Moyenne ± 1 écart-type",
        )
        # Reporter exactement le choix fait par GridSearchCV.
        lambda_retenu = lambdas[recherche.best_index_]
        ax.axvline(lambda_retenu, linestyle="--", color="0.4",
                   label=f"λ retenu = {lambda_retenu:g}")
        ax.set(title=nom, xlabel="λ = 1/C")
        formater_axe_log(ax)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Log loss en validation croisée")
    axes[0].figure.suptitle("Choix de la pénalisation sur les 5 plis internes")


def _coefficients_dans_unites_origine(pipeline):
    # La standardisation est apprise sur le jeu d'entraînement du modèle.
    # On utilise ses écarts-types pour retrouver les unités de départ.
    etapes = pipeline.named_steps
    return etapes["logisticregression"].coef_[0] / etapes["standardscaler"].scale_


def calculer_intervalles_bootstrap_penalises(
    LOGISTIQUE_entree_X, LOGISTIQUE_entree_y, LOGISTIQUE_sortie_modeles_penalises,
):
    """Calcule les quantiles des OR réajustés avec une pénalisation fixe."""

    # Rééchantillonner des lignes avec remise. Chaque tirage réajuste le scaler
    # et la logistique en gardant C et les colonnes du modèle final.
    repetitions = 500
    LOGISTIQUE_sortie_intervalles = {}
    for nom, recherche in LOGISTIQUE_sortie_modeles_penalises.items():
        print(f"[{nom}] Calcul des intervalles bootstrap sur {repetitions} tirages.", flush=True)
        # Chaque Ridge rééchantillonne sa matrice réduite et LASSO sa matrice complète.
        X_modele = LOGISTIQUE_entree_X[recherche.feature_names_in_]
        coefficients = np.empty((repetitions, X_modele.shape[1]))
        # Même suite de tirages pour Ridge et LASSO.
        generateur = np.random.default_rng(42)
        for repetition in range(repetitions):
            # Tirer autant de lignes que de patients, avec remplacement.
            indices = generateur.integers(len(LOGISTIQUE_entree_X), size=len(LOGISTIQUE_entree_X))
            # Cloner la configuration sans reprendre les coefficients déjà ajustés.
            modele = clone(recherche.best_estimator_).fit(
                X_modele.iloc[indices], LOGISTIQUE_entree_y.iloc[indices],
            )
            # Comparer les tirages après avoir remis leurs coefficients à la même échelle.
            coefficients[repetition] = _coefficients_dans_unites_origine(modele)
        # Les quantiles 2,5 % et 97,5 % résument la variabilité des estimations.
        LOGISTIQUE_sortie_intervalles[nom] = pd.DataFrame(
            np.exp(np.quantile(coefficients, [0.025, 0.975], axis=0)).T,
            index=X_modele.columns,
            columns=["IC 95 % bas", "IC 95 % haut"],
        )
    return LOGISTIQUE_sortie_intervalles


def afficher_selection_lasso(LOGISTIQUE_sortie_coefficients_lasso):

    # Seuls les coefficients exactement nuls entrent dans la liste des termes annulés.
    LOGISTIQUE_sortie_annules = LOGISTIQUE_sortie_coefficients_lasso.eq(0)
    LOGISTIQUE_sortie_termes_annules = LOGISTIQUE_sortie_annules.index[LOGISTIQUE_sortie_annules]
    LOGISTIQUE_sortie_termes_retenus = LOGISTIQUE_sortie_annules.index[~LOGISTIQUE_sortie_annules]
    _, LOGISTIQUE_sortie_axes_lasso = creer_figure("termes_retenus_et_annules_lasso", figsize=(11, 9))
    LOGISTIQUE_sortie_axes_lasso.set_title("LASSO — sélection dans le modèle final")
    LOGISTIQUE_sortie_axes_lasso.set_axis_off()
    # Dessiner la liste des zéros à gauche et les termes retenus à droite.
    for x, titre, termes in (
        (0.02, "Coefficient nul", LOGISTIQUE_sortie_termes_annules),
        (0.52, "Coefficient non nul", LOGISTIQUE_sortie_termes_retenus),
    ):
        LOGISTIQUE_sortie_axes_lasso.text(
            x, 0.96, f"{titre} ({len(termes)})", weight="bold", va="top"
        )
        LOGISTIQUE_sortie_axes_lasso.text(
            x, 0.91, "\n".join(termes) or "Aucun terme", va="top", fontsize=10, linespacing=1.5
        )

def afficher_or_selection(titre, tables, *, nom_fichier):
    """Affiche les estimations et intervalles sur des lignes communes."""
    # Utiliser l'union des termes dans l'ordre où ils apparaissent dans les tableaux.
    termes = pd.Index(dict.fromkeys(terme for table in tables.values() for terme in table.index))
    figure, axes = creer_figure(
        nom_fichier, 1, len(tables),
        figsize=(6 + 3 * len(tables), max(5, 0.38 * len(termes) + 2)),
        sharex=True, sharey=True,
    )
    # Gérer une figure individuelle et un comparatif avec la même boucle.
    axes = np.atleast_1d(axes)
    figure.suptitle(titre)
    positions = pd.Series(np.arange(len(termes)), index=termes)
    for ax, (nom, table), couleur in zip(axes, tables.items(), ("#185c98", "#7c3aed", "#08796b")):
        ax.axvline(1, linestyle="--", color="0.55")
        ax.set(title=f"{nom} · {len(table)} termes", xlabel="Odds ratio ajusté")
        formater_axe_log(ax)
        ax.grid(axis="y", alpha=0.18)
        # Un modèle reçoit un point uniquement sur les lignes de son tableau.
        lignes = positions.loc[table.index]
        ax.hlines(lignes, table["IC 95 % bas"], table["IC 95 % haut"], color=couleur)
        ax.scatter(table["OR ajusté"], lignes, color=couleur, s=24, zorder=3)
        # Les tableaux classiques portent les p-values. Les pénalisés portent le bootstrap.
        if "p-value" in table:
            ax.text(1.02, 1.01, "p-value", transform=ax.transAxes, fontweight="bold")
            for terme, p_value in table["p-value"].items():
                ax.text(
                    1.02, positions[terme], f"{p_value:.3g}", fontsize=9, va="center",
                    transform=ax.get_yaxis_transform(),
                )
    axes[0].set_yticks(positions, termes)
    axes[0].set_ylim(len(termes) - 0.5, -0.5)
    note = "Modèles pénalisés : intervalles bootstrap à 95 % avec C et termes fixés, sans p-values."
    if len(tables) > 1:
        note += "\nLigne vide = terme non retenu. Modèle classique : IC de Wald à 95 % et p-values non corrigées pour la sélection."
    figure.supxlabel(note, fontsize=9)


# ----- Exécution : deux Ridge sur les listes AIC et un LASSO sur X complet -----
LOGISTIQUE_sortie_modele_ridge_forward = regression_logistique_ridge(
    LOGISTIQUE_entree_X[LOGISTIQUE_sortie_tables_stepwise["forward"].index], LOGISTIQUE_entree_y,
)
LOGISTIQUE_sortie_modele_ridge_backward = regression_logistique_ridge(
    LOGISTIQUE_entree_X[LOGISTIQUE_sortie_tables_stepwise["backward"].index], LOGISTIQUE_entree_y,
)
# LASSO part de toutes les covariables et effectue sa propre sélection.
LOGISTIQUE_sortie_modele_lasso = regression_logistique_lasso(LOGISTIQUE_entree_X, LOGISTIQUE_entree_y)
# Regrouper les trois ajustements pour parcourir leurs résultats de la même façon.
LOGISTIQUE_sortie_modeles_penalises = {
    "Ridge forward": LOGISTIQUE_sortie_modele_ridge_forward,
    "Ridge backward": LOGISTIQUE_sortie_modele_ridge_backward,
    "LASSO": LOGISTIQUE_sortie_modele_lasso,
}
for nom, modele in LOGISTIQUE_sortie_modeles_penalises.items():
    print(f"{nom} — C retenu = {modele.best_params_['logisticregression__C']:.3g}")

# La grille explique le choix de C. Le bootstrap donne les intervalles des OR.
afficher_validation_penalisation(LOGISTIQUE_sortie_modeles_penalises)
LOGISTIQUE_sortie_intervalles_bootstrap = calculer_intervalles_bootstrap_penalises(
    LOGISTIQUE_entree_X, LOGISTIQUE_entree_y, LOGISTIQUE_sortie_modeles_penalises,
)
LOGISTIQUE_sortie_tables_penalisees = {}
for nom, modele in LOGISTIQUE_sortie_modeles_penalises.items():
    table = LOGISTIQUE_sortie_intervalles_bootstrap[nom].copy()
    # Une augmentation d'une unité multiplie les odds par exp(coefficient).
    table["OR ajusté"] = np.exp(_coefficients_dans_unites_origine(modele.best_estimator_))
    LOGISTIQUE_sortie_tables_penalisees[nom] = table

LOGISTIQUE_sortie_coefficients_lasso = pd.Series(
    LOGISTIQUE_sortie_modele_lasso.best_estimator_.named_steps["logisticregression"].coef_[0],
    index=LOGISTIQUE_entree_X.columns,
)
# Pour les comparatifs, garder uniquement les termes actifs du LASSO.
LOGISTIQUE_sortie_variables_lasso = LOGISTIQUE_sortie_coefficients_lasso[
    LOGISTIQUE_sortie_coefficients_lasso.ne(0)
].index
print(f"LASSO — {len(LOGISTIQUE_sortie_variables_lasso)} termes à coefficient non nul.")
print(", ".join(LOGISTIQUE_sortie_variables_lasso))
afficher_selection_lasso(LOGISTIQUE_sortie_coefficients_lasso)


# Quatre figures individuelles et deux comparaisons avec les termes non nuls du LASSO.
LOGISTIQUE_sortie_table_lasso = LOGISTIQUE_sortie_tables_penalisees["LASSO"]
afficher_or_selection(
    "Odds ratios du LASSO", {"LASSO": LOGISTIQUE_sortie_table_lasso}, nom_fichier="or_lasso",
)
for direction in ("forward", "backward"):
    nom_classique = f"Classique {direction}"
    nom_ridge = f"Ridge {direction}"
    # Le classique et Ridge d'une direction utilisent la même liste AIC.
    table_classique = LOGISTIQUE_sortie_tables_stepwise[direction]
    table_ridge = LOGISTIQUE_sortie_tables_penalisees[nom_ridge]
    afficher_forest_plot(
        table_classique, titre=f"Odds ratios — {nom_classique}",
        nom_fichier=f"or_logistique_classique_{direction}",
    )
    afficher_or_selection(
        f"Odds ratios — {nom_ridge}", {nom_ridge: table_ridge},
        nom_fichier=f"or_ridge_{direction}",
    )
    afficher_or_selection(
        f"Sélection {direction} AIC et LASSO",
        {
            nom_classique: table_classique,
            nom_ridge: table_ridge,
            "LASSO": LOGISTIQUE_sortie_table_lasso.loc[LOGISTIQUE_sortie_variables_lasso],
        },
        nom_fichier=f"or_comparatif_{direction}_classique_ridge_lasso",
    )

# %% 5. ADPLS et forêt aléatoire
# ###########################################################################
# 5. ADPLS ET FORÊT | Ajuster deux autres modèles sur X complet
# ###########################################################################

def analyse_discriminante_pls(ADPLS_entree_X, ADPLS_entree_y):
    """Ajuste une PLS supervisée suivie d'une logistique sur les scores."""

    class ScoresPLS(PLSRegression):
        def fit_transform(self, X, y=None):
            # Le classifieur reçoit les scores de X uniquement.
            return self.fit(X, y).transform(X)

    print("[ADPLS] Sélection du nombre de composantes et ajustement.", flush=True)
    # La PLS utilise X et y pour construire les composantes. La logistique
    # reçoit uniquement les scores et produit les probabilités de pneumonie.
    ADPLS_entree_pipeline = make_pipeline(
        ScoresPLS(scale=True),
        _creer_estimateur_logistique(penalite=None, max_iter=2000),
    )
    ADPLS_entree_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=43)
    # Limiter la grille à 10 composantes et au nombre de colonnes de X.
    ADPLS_entree_nb_composantes_max = min(10, ADPLS_entree_X.shape[1])
    # Le nombre de composantes est réglé dans les plis internes.
    ADPLS_sortie_modele = GridSearchCV(
        ADPLS_entree_pipeline,
        {"scorespls__n_components": list(range(1, ADPLS_entree_nb_composantes_max + 1))},
        scoring="neg_log_loss",
        cv=ADPLS_entree_cv,
        error_score="raise",
    )
    # Conserver le meilleur pipeline réajusté sur les données fournies.
    ADPLS_sortie_modele.fit(ADPLS_entree_X, ADPLS_entree_y)
    print(
        f"[ADPLS] Composantes retenues sur les données complètes : "
        f"{ADPLS_sortie_modele.best_params_['scorespls__n_components']}.",
        flush=True,
    )
    return ADPLS_sortie_modele


def afficher_plans_adpls(ADPLS_entree_X, ADPLS_entree_y, ADPLS_sortie_modele):
    """Trace les corrélations et les patients sur un plan PLS à deux axes."""
    # Récupérer l'étape PLS séparément du classifieur final.
    ADPLS_sortie_projection = ADPLS_sortie_modele.best_estimator_.named_steps["scorespls"]
    nb_composantes = ADPLS_sortie_projection.n_components
    sous_titre = "Deux premières composantes du modèle final"
    if nb_composantes == 1:
        # Une seconde composante est calculée uniquement pour dessiner le plan.
        ADPLS_sortie_projection = PLSRegression(n_components=2, scale=True)
        # Cet ajustement descriptif sert seulement à la figure.
        ADPLS_sortie_projection.fit(ADPLS_entree_X, ADPLS_entree_y)
        sous_titre = "Plan descriptif à deux composantes · modèle prédictif à une composante"

    # Chaque ligne est un patient et chaque colonne un axe du plan.
    ADPLS_sortie_scores = pd.DataFrame(
        ADPLS_sortie_projection.transform(ADPLS_entree_X)[:, :2],
        index=ADPLS_entree_X.index, columns=["PLS 1", "PLS 2"],
    )
    # Les flèches représentent les corrélations avec les axes PLS.
    # Le biplot colore les patients en fonction du statut observé.
    ADPLS_sortie_correlations = pd.DataFrame({
        axe: ADPLS_entree_X.corrwith(ADPLS_sortie_scores[axe])
        for axe in ADPLS_sortie_scores.columns
    })
    # Nommer les dix flèches les plus longues sur le cercle.
    termes_etiquetes = ADPLS_sortie_correlations.pow(2).sum(axis=1).nlargest(10).index

    ADPLS_sortie_scores_standardises = ADPLS_sortie_scores / ADPLS_sortie_scores.std(ddof=0)
    # Agrandir toutes les flèches du biplot par le même facteur.
    facteur_biplot = 0.7 * np.abs(ADPLS_sortie_scores_standardises.to_numpy()).max()

    figure, axes = creer_figure("adpls_cercle_correlations_et_biplot", 1, 2, figsize=(15, 7))
    figure.suptitle(f"ADPLS — {sous_titre}")
    cercle, biplot = axes
    cercle.set(title="Cercle des corrélations", xlim=(-1.12, 1.12), ylim=(-1.12, 1.12))
    # Le cercle unité donne le repère des corrélations sur les deux axes.
    cercle.add_patch(plt.Circle((0, 0), 1, fill=False, edgecolor="0.45"))

    for code, nom, couleur in ((0, "Sans pneumonie", "#185c98"), (1, "Avec pneumonie", "#b45309")):
        # Séparer les points selon la classe observée pour la légende.
        patients = ADPLS_sortie_scores_standardises.loc[ADPLS_entree_y.eq(code)]
        biplot.scatter(patients["PLS 1"], patients["PLS 2"], s=18, alpha=0.45,
                       color=couleur, label=f"{nom} (n={len(patients)})")
    biplot.set_title(f"Biplot des patients · flèches ×{facteur_biplot:.1f}")
    biplot.legend(loc="best")

    for ax, facteur in ((cercle, 1), (biplot, facteur_biplot)):
        ax.set(xlabel="PLS 1", ylabel="PLS 2", aspect="equal")
        ax.axhline(0, color="0.8", linewidth=0.8)
        ax.axvline(0, color="0.8", linewidth=0.8)
        for terme, (x, y) in (ADPLS_sortie_correlations * facteur).iterrows():
            # Les flèches étiquetées ressortent sans masquer les autres variables.
            couleur = "#08796b" if terme in termes_etiquetes else "0.72"
            ax.annotate("", (x, y), xytext=(0, 0),
                        arrowprops={"arrowstyle": "->", "color": couleur, "linewidth": 0.8})
            if terme in termes_etiquetes:
                ax.annotate(terme, (x, y), xytext=(4, 4), textcoords="offset points",
                            color=couleur, fontsize=8)

    figure.supxlabel("Les 10 variables les mieux représentées sur le plan sont nommées.", fontsize=9)
    return ADPLS_sortie_correlations


def foret_aleatoire(FORET_entree_X, FORET_entree_y):
    """Ajuste une forêt aléatoire pour prédire la pneumonie."""

    print("[Forêt aléatoire] Ajustement du modèle.", flush=True)
    # Les arbres utilisent les valeurs dans leurs unités de départ.
    FORET_sortie_modele = RandomForestClassifier(random_state=42)
    # Les probabilités seront obtenues en combinant les prédictions des arbres.
    return FORET_sortie_modele.fit(FORET_entree_X, FORET_entree_y)


def afficher_importance_foret(FORET_entree_X, FORET_entree_y, *, nb_termes=15, repetitions=10):
    """Importance par permutation de la forêt, mesurée sur des patients hors entraînement."""
    print("[Forêt aléatoire] Importance des variables par permutation hors plis.", flush=True)
    # Sur ses propres patients, la forêt prédit presque parfaitement : l'importance y serait
    # gonflée. On mesure donc la perte d'AUC sur le pli test, avec une forêt ajustée sans lui.
    plis = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pertes = []
    for entrainement, test in plis.split(FORET_entree_X, FORET_entree_y):
        foret = RandomForestClassifier(random_state=42).fit(
            FORET_entree_X.iloc[entrainement], FORET_entree_y.iloc[entrainement],
        )
        resultat = permutation_importance(
            foret, FORET_entree_X.iloc[test], FORET_entree_y.iloc[test],
            scoring="roc_auc", n_repeats=repetitions, random_state=42,
        )
        # Une colonne par répétition : garder toutes les mesures pour la dispersion.
        pertes.append(pd.DataFrame(resultat.importances, index=FORET_entree_X.columns))
    pertes = pd.concat(pertes, axis=1)
    resume = pd.DataFrame({"moyenne": pertes.mean(axis=1), "ecart_type": pertes.std(axis=1)})
    resume = resume.sort_values("moyenne", ascending=False)
    affiches = resume.head(nb_termes)

    figure, ax = creer_figure("foret_importance_permutation", figsize=(10, 0.36 * len(affiches) + 2.4))
    positions = np.arange(len(affiches))
    ax.axvline(0, color="0.55", linewidth=1)
    ax.errorbar(
        affiches["moyenne"], positions, xerr=affiches["ecart_type"],
        fmt="o", markersize=6, capsize=2, color="#a32452", ecolor="#a32452", elinewidth=1.6, alpha=0.85,
    )
    ax.set_yticks(positions, affiches.index)
    ax.set_ylim(len(affiches) - 0.5, -0.5)
    ax.grid(axis="x", color="#e3eaf0", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set(
        title=f"Forêt aléatoire — {len(affiches)} variables les plus utiles sur {len(resume)}",
        xlabel="Perte d'AUC quand la variable est mélangée",
    )
    figure.supxlabel(
        f"Validation croisée à 5 plis, {repetitions} permutations par pli · barres : ± 1 écart-type\n"
        "Perte proche de 0 ou négative : la forêt n'utilise pas réellement la variable",
        fontsize=9,
    )
    return resume

# ----- Exécution : ajuster l'ADPLS, tracer son plan, puis ajuster la forêt -----
ADPLS_sortie_modele = analyse_discriminante_pls(LOGISTIQUE_entree_X, LOGISTIQUE_entree_y)
ADPLS_sortie_correlations = afficher_plans_adpls(
    LOGISTIQUE_entree_X, LOGISTIQUE_entree_y, ADPLS_sortie_modele,
)
FORET_sortie_modele = foret_aleatoire(LOGISTIQUE_entree_X, LOGISTIQUE_entree_y)
FORET_sortie_importances = afficher_importance_foret(LOGISTIQUE_entree_X, LOGISTIQUE_entree_y)
print("\nForêt aléatoire — perte d'AUC hors plis par permutation (10 premières)")
print(FORET_sortie_importances.head(10).to_string(float_format=lambda valeur: f"{valeur:.4f}"))

# %% 6. Validation croisée et comparaison
# ###########################################################################
# 6. VALIDATION | Évaluer chaque patient sur un pli laissé de côté
# ###########################################################################

def predire_hors_plis(entree_X, entree_y, entree_modeles_ajustes, plis):
    """Calcule une probabilité hors pli par patient et par modèle."""

    # Inclure le Logit complet dans les métriques, en plus des modèles passés en entrée.
    entree_modeles = {
        "Classique": make_pipeline(
            StandardScaler(), _creer_estimateur_logistique(penalite=None, max_iter=2000),
        ),
        **entree_modeles_ajustes,
    }
    # Conserver l'index de X pour joindre les prédictions du même patient.
    sortie_probabilites = pd.DataFrame(index=entree_X.index)
    for nom, estimateur in entree_modeles.items():
        print(f"[Comparaison] Validation croisée du modèle {nom}.", flush=True)
        # Chaque patient reçoit une prédiction d'un modèle ajusté sans son pli.
        # La recherche d'hyperparamètres ne voit que le reste des patients.
        # La deuxième colonne de predict_proba correspond à la classe 1.
        sortie_probabilites[nom] = cross_val_predict(
            estimateur, entree_X, entree_y,
            cv=plis, method="predict_proba",
        )[:, 1]
    return sortie_probabilites


def predire_stepwise_hors_plis(LOGISTIQUE_entree_X, LOGISTIQUE_entree_y, plis):
    """Évalue les logistiques classique et Ridge après chaque sélection AIC."""
    # Prévoir une colonne par combinaison de sélection et d'ajustement.
    LOGISTIQUE_sortie_probabilites_stepwise = pd.DataFrame(
        index=LOGISTIQUE_entree_X.index,
        columns=["Classique forward", "Ridge forward", "Classique backward", "Ridge backward"],
        dtype=float,
    )
    for numero, (entrainement, test) in enumerate(plis, 1):
        print(f"[Logistiques après AIC] Validation croisée, pli {numero}/{len(plis)}.", flush=True)
        # Les indices du pli désignent les positions des patients dans la matrice.
        X_train = LOGISTIQUE_entree_X.iloc[entrainement]
        y_train = LOGISTIQUE_entree_y.iloc[entrainement]
        X_test = LOGISTIQUE_entree_X.iloc[test]
        # La sélection AIC ne voit que les patients d'entraînement.
        standardisation = StandardScaler().set_output(transform="pandas")
        X_train_classique = sm.add_constant(standardisation.fit_transform(X_train), has_constant="add")
        # Appliquer au test les moyennes et écarts-types appris sur l'entraînement.
        X_test_classique = sm.add_constant(standardisation.transform(X_test), has_constant="add")
        # Ce Logit fournit le point de départ de la sélection dans le pli.
        modele_complet = sm.Logit(y_train, X_train_classique).fit(disp=False)
        # Les deux modèles d'une même direction utilisent la même sélection.
        # Refaire l'AIC sur chaque entraînement évite d'utiliser le pli test.
        for direction in ("forward", "backward"):
            colonnes, _ = selection_stepwise_aic(modele_complet, direction=direction, afficher=False)
            # Ajuster les deux logistiques avec les colonnes retenues dans ce pli.
            if colonnes:
                colonnes_classiques = ["const", *colonnes]
                classique = sm.Logit(y_train, X_train_classique[colonnes_classiques]).fit(disp=False)
                # Prédire avec les colonnes du test dans le même ordre qu'à l'ajustement.
                probabilites_classique = classique.predict(X_test_classique[colonnes_classiques])
                # Ridge standardise lui-même son X brut à l'intérieur de son pipeline.
                ridge = regression_logistique_ridge(X_train[colonnes], y_train, afficher=False)
                probabilites_ridge = ridge.predict_proba(X_test[colonnes])[:, 1]
            else:
                # Une sélection vide donne un modèle à constante seule.
                probabilites_classique = probabilites_ridge = y_train.mean()
            # Écrire les probabilités uniquement pour les patients du pli test.
            LOGISTIQUE_sortie_probabilites_stepwise.loc[
                X_test.index, f"Classique {direction}"
            ] = probabilites_classique
            LOGISTIQUE_sortie_probabilites_stepwise.loc[
                X_test.index, f"Ridge {direction}"
            ] = probabilites_ridge
    return LOGISTIQUE_sortie_probabilites_stepwise


def calculer_metriques(entree_y, entree_probabilites, *, seuil=0.5):

    # AUC, Brier et log loss utilisent les probabilités. Les scores de
    # classification utilisent les classes obtenues avec le seuil indiqué.
    sortie_metriques = {}
    sortie_confusions = {}
    for nom in entree_probabilites:
        probabilites = entree_probabilites[nom]
        # ge inclut les patients dont la probabilité est exactement égale au seuil.
        classes = probabilites.ge(seuil)
        # Forcer l'ordre des classes pour lire toujours VN, FP, FN, VP.
        vn, fp, fn, vp = confusion_matrix(entree_y, classes, labels=[0, 1]).ravel()
        sortie_metriques[nom] = {
            "MSE (Brier)": mean_squared_error(entree_y, probabilites),
            "Log loss": log_loss(entree_y, probabilites),
            "AUC ROC": roc_auc_score(entree_y, probabilites),
            "Précision moyenne (AP)": average_precision_score(entree_y, probabilites),
            "Accuracy": accuracy_score(entree_y, classes),
            "Accuracy équilibrée": balanced_accuracy_score(entree_y, classes),
            "Recall": recall_score(entree_y, classes),
            "Spécificité": vn / (vn + fp),
            "Précision": precision_score(entree_y, classes, zero_division=0),
            "F1": f1_score(entree_y, classes, zero_division=0),
        }
        # Garder les effectifs bruts en plus des scores résumés.
        sortie_confusions[nom] = {"VN": vn, "FP": fp, "FN": fn, "VP": vp}
    return (
        pd.DataFrame.from_dict(sortie_metriques, orient="index"),
        pd.DataFrame.from_dict(sortie_confusions, orient="index"),
    )


def calculer_intervalles_metriques(entree_y, entree_probabilites, *, seuil, repetitions=1000):
    """IC à 95 % par bootstrap des patients, prédictions hors plis gardées fixes."""
    fonctions = {
        "Accuracy": lambda y, p: accuracy_score(y, p >= seuil),
        "Précision": lambda y, p: precision_score(y, p >= seuil, zero_division=0),
        "Recall": lambda y, p: recall_score(y, p >= seuil),
        "F1": lambda y, p: f1_score(y, p >= seuil, zero_division=0),
        "AUC ROC": roc_auc_score,
    }
    y = entree_y.to_numpy()
    generateur = np.random.default_rng(42)
    # Mêmes tirages de patients pour tous les modèles.
    tirages = [generateur.integers(len(y), size=len(y)) for _ in range(repetitions)]
    # Un tirage sans pneumonie ou sans non-cas ne permet pas de calculer l'AUC.
    tirages = [indices for indices in tirages if 0 < y[indices].sum() < len(indices)]
    bornes = {}
    for nom in entree_probabilites:
        probabilites = entree_probabilites[nom].to_numpy()
        valeurs = pd.DataFrame([
            {metrique: fonction(y[indices], probabilites[indices]) for metrique, fonction in fonctions.items()}
            for indices in tirages
        ])
        bornes[nom] = valeurs.quantile([0.025, 0.975])
    return bornes


def afficher_tableau_metriques(sortie_metriques, sortie_intervalles, nb_variables, *, seuil):
    """Affiche les scores hors plis et leurs IC dans une figure lisible."""
    # Seules les versions forward de la sélection AIC sont présentées.
    modeles = [nom for nom in sortie_metriques.index if not nom.endswith(" backward")]
    colonnes = ["Accuracy", "Précision", "Recall", "F1", "AUC ROC"]
    scores = sortie_metriques.loc[modeles, colonnes]
    # Comparer les valeurs exactes avant l'arrondi. Les ex æquo restent verts.
    meilleurs = scores.eq(scores.max())
    # Valeur sur la première ligne, IC à 95 % en dessous.
    valeurs = pd.DataFrame({
        colonne: [
            f"{scores.at[nom, colonne]:.3f}\n"
            f"[{sortie_intervalles[nom].at[0.025, colonne]:.2f} – {sortie_intervalles[nom].at[0.975, colonne]:.2f}]"
            for nom in modeles
        ]
        for colonne in colonnes
    }, index=modeles).rename(columns={"Recall": "Rappel"})
    # Le nombre de variables gardées suit directement le nom du modèle.
    valeurs.insert(0, "Variables\ngardées", nb_variables.reindex(modeles).astype(str))
    figure, ax = creer_figure("tableau_metriques_validation_croisee", figsize=(11, 0.75 * len(modeles) + 2))
    ax.set_axis_off()
    ax.set_title("Pneumonie · performances en validation croisée", pad=12, loc="left")
    # Une ligne par modèle, une colonne par métrique.
    tableau = ax.table(
        cellText=valeurs.reset_index().to_numpy(),
        colLabels=["Modèle", *valeurs.columns],
        colWidths=[0.22, 0.12, *([0.132] * len(colonnes))],
        cellLoc="center",
        bbox=[0, 0.13, 1, 0.84],
    )
    tableau.auto_set_font_size(False)
    tableau.set_fontsize(10)
    # Colorer l'en-tête et alterner les fonds des lignes pour faciliter la lecture.
    for (ligne, colonne), cellule in tableau.get_celld().items():
        cellule.set_edgecolor("white")
        if ligne == 0:
            cellule.set_facecolor("#234762")
            cellule.set_text_props(color="white", weight="bold")
        elif colonne > 1 and meilleurs.iat[ligne - 1, colonne - 2]:
            cellule.set_facecolor("#d2efdc")
            cellule.set_text_props(color="#14532d", weight="bold")
        else:
            cellule.set_facecolor("#eaf0f5" if ligne % 2 else "#f5f7fa")
        if colonne == 0:
            cellule.set_text_props(ha="left")
    seuil_affiche = f"{seuil:.2f}".replace(".", ",")
    figure.supxlabel(
        f"Prédictions hors plis · seuil de classification : {seuil_affiche}\n"
        "[IC à 95 %] : bootstrap des patients (1 000 tirages), prédictions hors plis fixées · "
        "Vert : meilleure valeur de la colonne",
        fontsize=9,
    )


def afficher_tableau_confusions(sortie_confusions, *, seuil):
    """Tableau des VP, FN, VN et FP en pourcentage de tous les patients, effectif entre parenthèses."""
    # Mêmes modèles que le tableau des métriques : versions forward seulement.
    modeles = [nom for nom in sortie_confusions.index if not nom.endswith(" backward")]
    colonnes = {
        "VP": "VP\npneumonie détectée",
        "FN": "FN\npneumonie manquée",
        "VN": "VN\nnon-cas bien classé",
        "FP": "FP\nfausse alerte",
    }
    effectifs = sortie_confusions.loc[modeles, list(colonnes)]
    total = effectifs.sum(axis=1)
    valeurs = pd.DataFrame({
        colonne: [
            f"{100 * effectifs.at[nom, colonne] / total[nom]:.1f} %\n({effectifs.at[nom, colonne]})"
            for nom in modeles
        ]
        for colonne in colonnes
    }, index=modeles)

    figure, ax = creer_figure("tableau_confusions_validation_croisee", figsize=(10, 0.75 * len(modeles) + 2))
    ax.set_axis_off()
    ax.set_title("Pneumonie · répartition des prédictions hors plis", pad=12, loc="left")
    tableau = ax.table(
        cellText=valeurs.reset_index().to_numpy(),
        colLabels=["Modèle", *colonnes.values()],
        colWidths=[0.24, *([0.19] * len(colonnes))],
        cellLoc="center",
        bbox=[0, 0.13, 1, 0.84],
    )
    tableau.auto_set_font_size(False)
    tableau.set_fontsize(10)
    # En-têtes verts pour les bonnes prédictions, rouges pour les erreurs.
    entetes = {1: "#1d6b45", 2: "#9b2c2c", 3: "#1d6b45", 4: "#9b2c2c"}
    for (ligne, colonne), cellule in tableau.get_celld().items():
        cellule.set_edgecolor("white")
        if ligne == 0:
            cellule.set_facecolor(entetes.get(colonne, "#234762"))
            cellule.set_text_props(color="white", weight="bold")
        else:
            cellule.set_facecolor("#eaf0f5" if ligne % 2 else "#f5f7fa")
        if colonne == 0:
            cellule.set_text_props(ha="left")
    seuil_affiche = f"{seuil:.2f}".replace(".", ",")
    figure.supxlabel(
        f"Pourcentage de tous les patients analysés (effectif entre parenthèses) · "
        f"seuil de classification : {seuil_affiche}\n"
        "Vert : bonne prédiction · rouge : erreur · chaque ligne fait 100 %",
        fontsize=9,
    )


def afficher_graphe_metriques(sortie_metriques, sortie_intervalles, entree_y, *, seuil):
    """Version graphique du tableau : un point et son IC à 95 % par modèle et par métrique."""
    # Mêmes modèles et même ordre que le tableau, couleurs reprises des courbes ROC.
    couleurs = {
        "Classique": "#5b6770",
        "Classique forward": "#185c98",
        "Ridge forward": "#b45309",
        "LASSO": "#08796b",
        "ADPLS": "#7c3aed",
        "Forêt aléatoire": "#a32452",
    }
    modeles = [nom for nom in sortie_metriques.index if not nom.endswith(" backward")]
    metriques = {"Accuracy": "Accuracy", "Précision": "Précision", "Recall": "Rappel",
                 "F1": "F1", "AUC ROC": "AUC ROC"}
    prevalence = entree_y.mean()
    # Référence d'un modèle sans information pour lire chaque métrique.
    references = {
        "Accuracy": (1 - prevalence, "1 − prévalence"),
        "Précision": (prevalence, "Prévalence"),
        "AUC ROC": (0.5, "Hasard"),
    }
    figure, axes = creer_figure(
        "graphe_metriques_validation_croisee", 1, len(metriques),
        figsize=(15, 0.55 * len(modeles) + 2.6), sharey=True,
    )
    figure.suptitle("Pneumonie · performances en validation croisée (IC à 95 %)")
    positions = np.arange(len(modeles))
    for ax, (metrique, titre) in zip(axes, metriques.items()):
        valeurs = sortie_metriques.loc[modeles, metrique]
        meilleur = valeurs.max()
        if metrique in references:
            niveau, libelle = references[metrique]
            ax.axvline(niveau, linestyle=":", color="0.55", linewidth=1.2)
            ax.annotate(libelle, (niveau, 1), xycoords=("data", "axes fraction"),
                        xytext=(3, 2), textcoords="offset points", fontsize=7.5, color="0.4")
        for position, nom in zip(positions, modeles):
            bas = sortie_intervalles[nom].at[0.025, metrique]
            haut = sortie_intervalles[nom].at[0.975, metrique]
            couleur = couleurs.get(nom, "#1f3342")
            ax.hlines(position, bas, haut, color=couleur, linewidth=2, alpha=0.75)
            ax.scatter(valeurs[nom], position, s=46, color=couleur, zorder=3,
                       edgecolor="white", linewidth=1.2)
            # Valeur au-dessus du point, en gras pour la meilleure de la colonne.
            ax.annotate(f"{valeurs[nom]:.2f}", (valeurs[nom], position), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8,
                        weight="bold" if valeurs[nom] == meilleur else "normal")
        ax.set(title=titre, xlim=(0, 1))
        # Trois étiquettes suffisent ; les quarts restent visibles par la grille.
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xticks([0.25, 0.75], minor=True)
        ax.grid(axis="x", which="both", color="#e3eaf0", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].set_yticks(positions, modeles)
    axes[0].set_ylim(len(modeles) - 0.4, -0.7)
    seuil_affiche = f"{seuil:.2f}".replace(".", ",")
    figure.supxlabel(
        f"Prédictions hors plis · seuil de classification : {seuil_affiche} · "
        "IC à 95 % : bootstrap des patients (1 000 tirages) · valeur en gras : meilleure de la colonne\n"
        "Pointillés : modèle sans information (1 − prévalence = tout prédire « sans pneumonie »)",
        fontsize=9,
    )


# ----- Exécution : créer les cinq plis communs et calculer les probabilités -----
# La stratification conserve des proportions de pneumonie proches entre plis.
validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
plis = list(validation.split(LOGISTIQUE_entree_X, LOGISTIQUE_entree_y))
modeles_a_comparer = {
    "LASSO": LOGISTIQUE_sortie_modele_lasso,
    "ADPLS": ADPLS_sortie_modele,
    "Forêt aléatoire": FORET_sortie_modele,
}
sortie_probabilites = predire_hors_plis(
    LOGISTIQUE_entree_X, LOGISTIQUE_entree_y, modeles_a_comparer, plis,
)
# Ajouter les deux modèles de chaque direction avec les mêmes plis externes.
sortie_probabilites_stepwise = predire_stepwise_hors_plis(
    LOGISTIQUE_entree_X, LOGISTIQUE_entree_y, plis,
)
# Aligner les deux familles de prédictions sur les mêmes lignes de patients.
sortie_probabilites = sortie_probabilites.join(sortie_probabilites_stepwise)
sortie_probabilites = sortie_probabilites[
    ["Classique", "Classique forward", "Ridge forward", "Classique backward", "Ridge backward",
     "LASSO", "ADPLS", "Forêt aléatoire"]
]
# ----- Figures et tableaux : une ROC par direction et les métriques communes -----
for direction in ("forward", "backward"):
    _, sortie_axes_roc = creer_figure(f"roc_comparatif_{direction}", figsize=(8, 7))
    # Seuls le classique et Ridge ont une version différente dans chaque figure.
    modeles_roc = (
        (f"Classique {direction}", "#185c98"),
        (f"Ridge {direction}", "#b45309"),
        ("LASSO", "#08796b"),
        ("ADPLS", "#7c3aed"),
        ("Forêt aléatoire", "#a32452"),
    )
    for nom, couleur in modeles_roc:
        courbe_roc = RocCurveDisplay.from_predictions(
            LOGISTIQUE_entree_y, sortie_probabilites[nom], name=nom, ax=sortie_axes_roc,
        )
        # Traits pleins légèrement transparents pour lire les courbes qui se croisent.
        courbe_roc.line_.set(color=couleur, linestyle="-", linewidth=2, alpha=0.75)
    sortie_axes_roc.legend(loc="lower right")
    # La diagonale sert de référence pour un classement aléatoire.
    sortie_axes_roc.plot([0, 1], [0, 1], ":", color="0.55")
    sortie_axes_roc.grid(color="#e3eaf0", linewidth=0.7)
    sortie_axes_roc.xaxis.set_major_formatter(PercentFormatter(1))
    sortie_axes_roc.yaxis.set_major_formatter(PercentFormatter(1))
    sortie_axes_roc.set(
        title=f"Comparaison ROC — {direction.capitalize()} AIC",
        xlabel="Taux de faux positifs",
        ylabel="Taux de vrais positifs",
        aspect="equal",
    )
# Utiliser un seuil commun à tous les modèles pour les mesures de classification.
seuil_classification = 0.5
sortie_metriques, sortie_confusions = calculer_metriques(
    LOGISTIQUE_entree_y, sortie_probabilites, seuil=seuil_classification,
)
# Le graphique et le terminal utilisent les mêmes résultats numériques.
# Nombre de colonnes de X utilisées par chaque modèle ajusté sur toutes les données.
nb_variables_gardees = pd.Series({
    "Classique": LOGISTIQUE_entree_X.shape[1],
    **{
        f"{modele} {direction}": len(LOGISTIQUE_sortie_tables_stepwise[direction].index)
        for direction in ("forward", "backward") for modele in ("Classique", "Ridge")
    },
    "LASSO": len(LOGISTIQUE_sortie_variables_lasso),
    "ADPLS": LOGISTIQUE_entree_X.shape[1],
    "Forêt aléatoire": LOGISTIQUE_entree_X.shape[1],
})
sortie_intervalles_metriques = calculer_intervalles_metriques(
    LOGISTIQUE_entree_y, sortie_probabilites, seuil=seuil_classification,
)
afficher_tableau_metriques(
    sortie_metriques, sortie_intervalles_metriques, nb_variables_gardees, seuil=seuil_classification,
)
afficher_graphe_metriques(
    sortie_metriques, sortie_intervalles_metriques, LOGISTIQUE_entree_y, seuil=seuil_classification,
)
afficher_tableau_confusions(sortie_confusions, seuil=seuil_classification)
print("\nMétriques hors plis — classe positive : pneumonie, seuil de classification : 0,50")
print(sortie_metriques.T.to_string(float_format=lambda valeur: f"{valeur:.3f}"))
print("\nMatrices de confusion — VN, FP, FN et VP")
print(sortie_confusions.to_string())

# %% 7. Importance et direction des variables
# ###########################################################################
# 7. INTERPRÉTATION | Comparer ce que chaque modèle a appris avec SHAP
# ###########################################################################

def calculer_shap_modeles(entree_X):
    """Valeurs SHAP par patient et par variable pour chaque modèle ajusté sur toutes les données."""

    def lineaire(coefficients, moyennes, ecarts_types):
        # En log-odds, un modèle linéaire a un SHAP exact : coefficient × écart à la moyenne.
        colonnes = coefficients.index
        valeurs = (entree_X[colonnes] - moyennes[colonnes]) / ecarts_types[colonnes] * coefficients
        # Une variable absente du modèle a une contribution nulle.
        return valeurs.reindex(columns=entree_X.columns, fill_value=0.0)

    def pipeline_penalise(recherche):
        etapes = recherche.best_estimator_.named_steps
        colonnes = recherche.feature_names_in_
        echelle = etapes["standardscaler"]
        return lineaire(
            pd.Series(etapes["logisticregression"].coef_[0], index=colonnes),
            pd.Series(echelle.mean_, index=colonnes),
            pd.Series(echelle.scale_, index=colonnes),
        )

    # Les Logit classiques ont été ajustés sur X standardisé avec l'écart-type sans correction.
    moyennes, ecarts_types = entree_X.mean(), entree_X.std(ddof=0)
    sortie_shap = {
        "Classique": lineaire(LOGISTIQUE_sortie_modele.params.drop("const"), moyennes, ecarts_types),
        "Classique forward": lineaire(
            LOGISTIQUE_sortie_modeles_stepwise["forward"].params.drop("const"), moyennes, ecarts_types,
        ),
        "Ridge forward": pipeline_penalise(LOGISTIQUE_sortie_modele_ridge_forward),
        "LASSO": pipeline_penalise(LOGISTIQUE_sortie_modele_lasso),
    }
    # L'ADPLS reste linéaire en X : scores PLS = X standardisé × rotations, puis logistique.
    etapes = ADPLS_sortie_modele.best_estimator_.named_steps
    pls = etapes["scorespls"]
    sortie_shap["ADPLS"] = lineaire(
        pd.Series(pls.x_rotations_ @ etapes["logisticregression"].coef_[0], index=entree_X.columns),
        pd.Series(pls._x_mean, index=entree_X.columns),
        pd.Series(pls._x_std, index=entree_X.columns),
    )
    # La forêt n'est pas linéaire : TreeSHAP calcule les contributions exactes, en probabilité.
    print("[SHAP] Calcul des contributions de la forêt aléatoire.", flush=True)
    valeurs_foret = shap.TreeExplainer(FORET_sortie_modele).shap_values(entree_X)
    valeurs_foret = valeurs_foret[1] if isinstance(valeurs_foret, list) else valeurs_foret
    if valeurs_foret.ndim == 3:
        # Garder la contribution à la probabilité de la classe 1 (pneumonie).
        valeurs_foret = valeurs_foret[:, :, 1]
    sortie_shap["Forêt aléatoire"] = pd.DataFrame(
        valeurs_foret, index=entree_X.index, columns=entree_X.columns,
    )
    return sortie_shap


def resumer_shap(entree_X, sortie_shap):
    """Part de l'importance de chaque variable (%), signée par sa direction d'effet."""
    resume = {}
    for nom, valeurs in sortie_shap.items():
        importance = valeurs.abs().mean()
        part = 100 * importance / importance.sum()
        # Direction : une valeur élevée de la variable pousse-t-elle vers la pneumonie ?
        direction = pd.Series({
            colonne: np.sign(np.corrcoef(entree_X[colonne], valeurs[colonne])[0, 1])
            if valeurs[colonne].std() > 0 and entree_X[colonne].std() > 0 else 0.0
            for colonne in entree_X.columns
        })
        resume[nom] = part * direction
    return pd.DataFrame(resume)


def afficher_carte_shap(resume_signe, *, nb_termes=20):
    """Carte variables × modèles : couleur = direction, intensité = part de l'importance."""
    # Classer les variables par importance moyenne sur l'ensemble des modèles.
    ordre = resume_signe.abs().mean(axis=1).sort_values(ascending=False).index[:nb_termes]
    carte = resume_signe.loc[ordre]
    limite = np.abs(carte.to_numpy()).max()
    figure, ax = creer_figure("shap_carte_importance_direction", figsize=(10.5, 0.36 * len(carte) + 2.6))
    image = ax.imshow(carte.to_numpy(), cmap="RdBu_r", vmin=-limite, vmax=limite, aspect="auto")
    ax.set_xticks(
        np.arange(carte.shape[1]),
        [nom.replace(" ", "\n", 1) for nom in carte.columns],
    )
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(carte)), carte.index)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    # Fines lignes blanches entre les cases pour les séparer.
    ax.set_xticks(np.arange(carte.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(carte) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for (ligne, colonne), valeur in np.ndenumerate(carte.to_numpy()):
        texte = "–" if valeur == 0 else f"{valeur:+.0f}"
        couleur = "white" if abs(valeur) > 0.55 * limite else "#1f3342"
        ax.text(colonne, ligne, texte, ha="center", va="center", fontsize=8.5, color=couleur)
    barre = figure.colorbar(image, ax=ax, shrink=0.6, pad=0.02)
    barre.set_label("Part de l'importance du modèle (%)\nrouge : vers la pneumonie · bleu : à l'opposé")
    ax.set_title("Variables les plus utilisées par chaque modèle et sens de leur effet")
    figure.supxlabel(
        f"{len(carte)} variables les plus importantes en moyenne · valeurs SHAP sur tous les patients\n"
        "Chiffre : part de l'importance totale du modèle, signe = effet d'une valeur élevée · "
        "« – » : variable absente du modèle",
        fontsize=9,
    )


def afficher_beeswarm_foret(entree_X, valeurs_shap, *, nb_termes=15):
    """Un point par patient : effet de chaque variable sur la probabilité prédite par la forêt."""
    figure, ax = creer_figure("shap_beeswarm_foret", figsize=(10, 0.4 * nb_termes + 2.4))
    explication = shap.Explanation(
        values=valeurs_shap.to_numpy(), data=entree_X.to_numpy(),
        feature_names=list(entree_X.columns),
    )
    shap.plots.beeswarm(explication, max_display=nb_termes, show=False, ax=ax, plot_size=None)
    ax.set_title("Forêt aléatoire — effet de chaque variable, patient par patient")
    ax.set_xlabel("Contribution SHAP à la probabilité de pneumonie", fontsize=10)
    # Traduire les libellés anglais de shap et ramener la police au style des autres figures.
    ax.tick_params(labelsize=9)
    ax.set_yticks(
        ax.get_yticks(),
        [
            etiquette.get_text().replace("Sum of ", "Somme des ").replace(" other features", " autres variables")
            for etiquette in ax.get_yticklabels()
        ],
    )
    for barre in figure.axes:
        if barre is not ax:
            barre.set_ylabel("Valeur de la variable", fontsize=10)
            barre.set_yticklabels(["Basse", "Haute"], fontsize=9)
    figure.supxlabel(
        "Couleur : valeur de la variable (bleu = basse, rouge = haute) · "
        "à droite de 0 : pousse vers la pneumonie\n"
        "Contributions calculées sur les patients d'apprentissage : elles décrivent le modèle, "
        "pas des facteurs de risque démontrés",
        fontsize=9,
    )


# ----- Exécution : SHAP de chaque modèle, carte comparative et détail de la forêt -----
SHAP_sortie_valeurs = calculer_shap_modeles(LOGISTIQUE_entree_X)
SHAP_sortie_resume = resumer_shap(LOGISTIQUE_entree_X, SHAP_sortie_valeurs)
afficher_carte_shap(SHAP_sortie_resume)
afficher_beeswarm_foret(LOGISTIQUE_entree_X, SHAP_sortie_valeurs["Forêt aléatoire"])
print("\nPart signée de l'importance SHAP (%) — 10 variables les plus importantes en moyenne")
print(
    SHAP_sortie_resume.loc[SHAP_sortie_resume.abs().mean(axis=1).nlargest(10).index]
    .to_string(float_format=lambda valeur: f"{valeur:+.1f}")
)

# Enregistrer dans l'ordre de création. Le script termine après le dernier PNG.
print("[Comparaison] Comparaison terminée. Enregistrement des graphiques.", flush=True)
enregistrer_figures()
print(f"[Figures] {len(figures_a_enregistrer)} PNG enregistrés dans {dossier_figures}.", flush=True)
