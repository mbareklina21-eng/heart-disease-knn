"""Prédiction de maladie cardiaque avec l'algorithme KNN (k plus proches voisins).

Usage : python heart_knn.py
Les graphiques sont enregistrés dans le dossier results/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # enregistre les graphiques sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DOSSIER = Path(__file__).parent
RESULTATS = DOSSIER / "results"
SEED = 42
# Dans ce fichier, 0 = malade et 1 = sain (voir le README)
CLASSES = ["malade", "sain"]


def charger_donnees():
    """Lit le CSV et retire les lignes incomplètes ou en double."""
    df = pd.read_csv(DOSSIER / "data" / "heart.csv", encoding="utf-8-sig")
    avant = len(df)
    df = df.dropna().drop_duplicates()
    print(f"{avant} lignes lues, {len(df)} après nettoyage")
    return df.drop(columns="target"), df["target"]


def chercher_meilleur_k(X_train, y_train):
    """Choisit k par validation croisée, uniquement sur les données d'entraînement.

    La normalisation est dans le pipeline : elle est recalculée à chaque découpage,
    donc aucune information du jeu de validation ne fuit vers l'entraînement.
    """
    modele = make_pipeline(StandardScaler(), KNeighborsClassifier())
    recherche = GridSearchCV(
        modele,
        {"kneighborsclassifier__n_neighbors": range(1, 62, 2)},  # k impair : pas d'égalité de votes
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="accuracy",
    )
    return recherche.fit(X_train, y_train)


def tracer_choix_de_k(recherche, best_k):
    k = [p["kneighborsclassifier__n_neighbors"] for p in recherche.cv_results_["params"]]
    plt.figure(figsize=(8, 4.5))
    plt.plot(k, recherche.cv_results_["mean_test_score"], marker="o")
    plt.axvline(best_k, color="red", linestyle="--", label=f"k retenu = {best_k}")
    plt.xlabel("Nombre de voisins (k)")
    plt.ylabel("Exactitude moyenne (validation croisée)")
    plt.title("Choix de k")
    plt.xticks(k[::3])
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(RESULTATS / "choix_k.png", dpi=130, bbox_inches="tight")
    plt.close()


def main():
    RESULTATS.mkdir(exist_ok=True)
    X, y = charger_donnees()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Entraînement : {len(X_train)} patients, test : {len(X_test)} patients")

    reference = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    print(f"Référence (classe majoritaire) : {reference.score(X_test, y_test):.3f}")

    recherche = chercher_meilleur_k(X_train, y_train)
    best_k = recherche.best_params_["kneighborsclassifier__n_neighbors"]
    print(f"Meilleur k : {best_k} (validation croisée : {recherche.best_score_:.3f})")

    # Le jeu de test ne sert qu'une fois, à la fin
    y_pred = recherche.predict(X_test)
    print(f"Exactitude sur le test : {accuracy_score(y_test, y_pred):.3f}\n")
    print(classification_report(y_test, y_pred, target_names=CLASSES))

    tracer_choix_de_k(recherche, best_k)
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=CLASSES, cmap="Blues", colorbar=False)
    plt.title(f"Matrice de confusion (k = {best_k})")
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.savefig(RESULTATS / "matrice_confusion.png", dpi=130, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
