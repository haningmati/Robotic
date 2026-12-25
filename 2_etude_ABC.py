"""Étape 2 — L'étude comparative (A) règles / (B) IA seule / (C) IA + physique, sur personnes jamais vues.

Usage : python 2_etude_ABC.py            (environ 10 minutes : 2 sources x 5 graines x 3 tailles x personnes)
        python 2_etude_ABC.py --rapide   (1 graine, pour vérifier que tout tourne : environ 2 minutes)
Résultats : resultats/etude_<source>.json   (toutes les mesures, relues par 3_figures_et_bilan.py)
"""
import sys, json, os, time
import numpy as np
from movewise import etude as E, modele as M
from movewise.config import RESULTATS, CLASSES

rapide = "--rapide" in sys.argv
sources = [a for a in sys.argv[1:] if not a.startswith("--")] or ["rehab", "minjerk"]
os.makedirs(RESULTATS, exist_ok=True)
for source in sources:
    t0 = time.time()
    print(f"=== Source des gestes : {source} ===")
    jeu, flux, rejeux = E.preparer(source)
    print(f"  {len(jeu['y'])} fenêtres de 2 s, {len(set(jeu['personne'].tolist()))} personnes ;",
          {c: int(n) for c, n in zip(CLASSES, np.bincount(jeu['y'], minlength=5))})
    lignes, pred = E.une_personne_de_cote(jeu, graines=range(1 if rapide else 5))
    y = jeu["y"]; tout = np.ones(len(y), bool)
    sortie = dict(source=source, lignes=lignes, n_fenetres=int(len(y)), y=y.tolist(),
                  personne=jeu["personne"].tolist(), predictions={v: pred[v].tolist() for v in "ABC"},
                  par_repetition={v: E.bilan_par_repetition(jeu, tout, pred[v]) for v in "ABC"})
    b, c, p = M.mcnemar(pred["B"] == y, pred["C"] == y); sortie["mcnemar_B_C"] = dict(b=b, c=c, p=p)
    b, c, p = M.mcnemar(pred["A"] == y, pred["C"] == y); sortie["mcnemar_A_C"] = dict(b=b, c=c, p=p)
    json.dump(sortie, open(os.path.join(RESULTATS, f"etude_{source}.json"), "w", encoding="utf-8"))
    print(f"  terminé en {time.time() - t0:.0f} s -> resultats/etude_{source}.json")
