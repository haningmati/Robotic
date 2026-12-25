"""Étape 1 — Les données réelles : ce que contient REHAB24-6 pour notre exercice, et ce qu'on en tire.

Usage : python 1_donnees_reelles.py
(Le fichier donnees/rehab24_6_ex1_bras.npz est fourni ; pour le reconstruire : outils/preparer_rehab.py.)
"""
import numpy as np
from movewise import donnees as D, physique as P

gabarits = D.charger_rehab()
personnes = sorted({g["personne"] for g in gabarits})
print(f"{len(gabarits)} répétitions réelles d'abduction du bras droit, {len(personnes)} personnes (REHAB24-6, exercice 1)")
print(f"{'personne':>9} {'correctes':>10} {'incorrectes':>12} {'amplitude (°)':>14} {'montée T (s)':>13} {'r':>6} {'e_mj':>7}")
for p in personnes:
    g = [x for x in gabarits if x["personne"] == p]
    print(f"{p:>9} {sum(x['correct'] for x in g):>10} {sum(1 - x['correct'] for x in g):>12} {np.degrees(np.mean([x['amplitude'] for x in g])):>14.0f}"
          f" {np.mean([x['duree_montee'] for x in g]):>13.2f} {np.mean([x['r'] for x in g]):>6.2f} {np.mean([x['e_mj'] for x in g]):>7.3f}")
r = np.array([g["r"] for g in gabarits]); e = np.array([g["e_mj"] for g in gabarits]); T = np.array([g["duree_montee"] for g in gabarits])
print(f"\nMontée réelle : durée médiane {np.median(T):.2f} s (de {T.min():.2f} à {T.max():.2f} s)")
print(f"Rapport r = vitesse max x T / A : médiane {np.median(r):.2f} (un geste parfaitement lisse donne 1,875)")
print(f"Écart au geste lisse e_mj : médiane {np.median(e):.3f} (0 pour un geste parfaitement lisse)")
coude = [np.degrees(np.max(np.abs(g["theta_f"] - g["theta_u"]))) for g in gabarits]
print(f"Écart maximal entre l'angle de l'avant-bras et celui du bras pendant un geste : médiane {np.median(coude):.0f}° "
      "(le capteur sur l'avant-bras ne mesure l'abduction de l'épaule que coude tendu)")
print("\nCe que REHAB24-6 ne contient PAS : aucune mesure d'accéléromètre ou de gyroscope, aucune étiquette « amplitude insuffisante »"
      "\nou « trop rapide » (seulement correct / incorrect). Le capteur est donc virtuel, et les classes du cahier sont obtenues"
      "\nen réglant l'amplitude et la durée des gestes réels (movewise/donnees.py).")

# ---- Peut-on prédire l'étiquette « correct / incorrect » du kinésithérapeute avec nos indicateurs ? ---------------
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
y = np.array([g["correct"] for g in gabarits]); qui = np.array([g["personne"] for g in gabarits])
plan = [np.degrees(np.median(np.abs(g["phi_f"][np.argsort(g["theta_f"])[-40:]]))) for g in gabarits]      # plan du geste au sommet
jeux = {"A, T, r, e_mj (ce que voit le capteur)": np.c_[np.degrees([g["amplitude"] for g in gabarits]), T, r, e],
        "+ plan du geste et coude (ce que voit la caméra)": np.c_[np.degrees([g["amplitude"] for g in gabarits]), T, r, e, plan, coude]}
print(f"\nÉtiquette réelle du kinésithérapeute (correct / incorrect), une personne laissée de côté à tour de rôle "
      f"(hasard : {100 * max(y.mean(), 1 - y.mean()):.0f} %) :")
for nom, X in jeux.items():
    pred = np.zeros(len(y), int)
    for p in personnes:
        test = qui == p
        pred[test] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X[~test], y[~test]).predict(X[test])
    print(f"  régression logistique sur {nom} : {100 * np.mean(pred == y):.0f} %")
print("  -> les fautes de REHAB24-6 changent d'une personne à l'autre (plan du geste, coude, tronc) : ce ne sont pas les classes"
      "\n     du cahier. Pour juger « correct / incorrect » au sens du kinésithérapeute, il faudra vos propres enregistrements.")
