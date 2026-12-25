"""Étape 3 — Le modèle final : entraînement, int8, robustesse, test en flux, export vers l'Arduino.

Découpage du cahier des charges : 2 personnes réservées au test dès le départ, jamais vues à l'entraînement.
Usage : python 3_modele_final.py
Sorties : resultats/modele_final.npz (relu par le simulateur), resultats/modele_final.json (toutes les mesures),
          arduino/movewise/model.h (poids pour la carte), tests/flux_test.bin (flux rejoués par le test C = Python).
"""
import json, os, time
import numpy as np
from movewise import etude as E, modele as M, donnees as D, decision as DEC, export
from movewise.config import *

SOURCE, GRAINE = "rehab", 42
t0 = time.time()
jeu, flux, rejeux = E.preparer(SOURCE)
y = jeu["y"]; test = np.isin(jeu["personne"], E.TEST_CAHIER[SOURCE]); app = ~test
print(f"Entraînement : {app.sum()} fenêtres ({len(set(jeu['personne'][app].tolist()))} personnes) | "
      f"test : {test.sum()} fenêtres (personnes {E.TEST_CAHIER[SOURCE]}, jamais vues)")
# (C) apprend aussi sur les fenêtres qui finissent à la fin d'une répétition : c'est là que la carte rend son verdict
fins_app = ~np.isin(jeu["personne_fin"], E.TEST_CAHIER[SOURCE])
seuils, mb, mc, _ = E.entrainer_variantes(jeu, app, GRAINE, fins_de_repetition=fins_app)
print(f"  + {fins_app.sum()} fins de répétition (personnes d'entraînement) ajoutées à l'apprentissage de (C)")
q = {"B": M.quantifier(mb, jeu["B"][app]), "C": M.quantifier(mc, jeu["C"][app])}
bilan = dict(source=SOURCE, graine=GRAINE, personnes_test=list(E.TEST_CAHIER[SOURCE]), n_test=int(test.sum()), seuils=seuils,
             parametres=dict(B=mb.n_parametres, C=mc.n_parametres), octets=dict(B=M.octets_modele(q["B"]), C=M.octets_modele(q["C"])))

# ---- 1. Justesse sur les 2 personnes jamais vues : flottant et int8 -------------------------------------------
pred = dict(A=M.regles(jeu["C"][test], seuils), B=mb.predire(jeu["B"][test]), C=mc.predire(jeu["C"][test]),
            B_int8=M.predire_int8(q["B"], jeu["B"][test])[0], C_int8=M.predire_int8(q["C"], jeu["C"][test])[0])
bilan["test"] = {}
for nom, p in pred.items():
    bas, haut = M.wilson(float(np.mean(p == y[test])), int(test.sum()))
    conf = np.zeros((5, 5), int); np.add.at(conf, (y[test], p), 1)
    bilan["test"][nom] = dict(justesse=float(np.mean(p == y[test])), wilson=[bas, haut], rappel_moyen=float(np.nanmean(M.rappels(y[test], p))),
                              rappels=M.rappels(y[test], p).tolist(), confusion=conf.tolist(),
                              par_repetition=E.bilan_par_repetition(jeu, test, p))
    print(f"  {nom:7s} justesse {100*np.mean(p == y[test]):5.1f} %  [{100*bas:.1f} ; {100*haut:.1f}]  rappel moyen {100*np.nanmean(M.rappels(y[test], p)):5.1f} %"
          f"  | par répétition {100*bilan['test'][nom]['par_repetition']['justesse_exercice']:5.1f} %")
bilan["accord_float_int8"] = dict(B=float(np.mean(pred["B"] == pred["B_int8"])), C=float(np.mean(pred["C"] == pred["C_int8"])))

# ---- 2. Références du cahier : arbre de décision (profondeur <= 6) et réseau plus large 24 -> 32 -> 16 -> 5 ----
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
arbre = DecisionTreeClassifier(max_depth=6, random_state=GRAINE, class_weight="balanced").fit(jeu["B"][app], y[app])
large = MLPClassifier((32, 16), learning_rate_init=1e-3, batch_size=32, max_iter=100, early_stopping=True, n_iter_no_change=15,
                      random_state=GRAINE).fit((jeu["B"][app] - mb.mu) / mb.sigma, y[app])
bilan["references"] = dict(arbre=dict(justesse=float(arbre.score(jeu["B"][test], y[test])), noeuds=int(arbre.tree_.node_count)),
                           mlp_large=dict(justesse=float(large.score((jeu["B"][test] - mb.mu) / mb.sigma, y[test])),
                                          parametres=int(sum(w.size for w in large.coefs_) + sum(b.size for b in large.intercepts_))))
print(f"  arbre (profondeur 6, {arbre.tree_.node_count} nœuds) : {100*bilan['references']['arbre']['justesse']:.1f} % | "
      f"MLP 24-32-16-5 ({bilan['references']['mlp_large']['parametres']} paramètres) : {100*bilan['references']['mlp_large']['justesse']:.1f} %")

# ---- 3. Robustesse (cahier, section 4) : mêmes gestes, capteur ou bras modifié, modèle inchangé ------------------
def tourner(deg):   return lambda m: m.update(rotation_montage=m["rotation_montage"] + np.radians(deg))
def decaler(cm):    return lambda m: m.update(position_capteur=m["position_capteur"] + cm / 100)
def bruit(k):       return lambda m: m.update(bruit_facteur=k)
def incliner(deg):  return lambda m: m.update(inclinaison=(m["inclinaison"][0] + np.radians(deg), m["inclinaison"][1]))
essais = [("nominal", None, False), ("capteur tourné de 30°", tourner(30), False), ("capteur tourné de 90°", tourner(90), False),
          ("capteur décalé de 6 cm", decaler(6), False), ("carte inclinée de 10°", incliner(10), False),
          ("bruit du capteur x 3", bruit(3), False), ("bras gauche (même montage)", None, True)]
bilan["robustesse"] = {}
for nom, modif, gauche in essais:
    j2, _, _ = E.preparer(SOURCE, modifier_montage=modif, bras_gauche=gauche) if (modif or gauche) else (jeu, None, None)
    t2 = np.isin(j2["personne"], E.TEST_CAHIER[SOURCE]); y2 = j2["y"][t2]
    r = dict(A=float(np.mean(M.regles(j2["C"][t2], seuils) == y2)), B=float(np.mean(M.predire_int8(q["B"], j2["B"][t2])[0] == y2)),
             C=float(np.mean(M.predire_int8(q["C"], j2["C"][t2])[0] == y2)))
    bilan["robustesse"][nom] = r
    print(f"  robustesse — {nom:28s}: A {100*r['A']:5.1f} %  B {100*r['B']:5.1f} %  C {100*r['C']:5.1f} %")

# ---- 4. Accord des angles IMU / vérité (Bland-Altman), sur les personnes de test ---------------------------------
ecarts = {}
for f, r in zip(flux, rejeux):
    if f["personne"] in E.TEST_CAHIER[SOURCE]:
        ecarts.setdefault(int(f["personne"]), []).append(np.c_[f["theta"][60:], r["theta"][60:]])
bilan["bland_altman"] = {}
for p, v in ecarts.items():
    v = np.concatenate(v); d = v[:, 1] - v[:, 0]
    bilan["bland_altman"][p] = dict(biais=float(d.mean()), ecart_type=float(d.std()), limites=[float(d.mean() - 1.96 * d.std()), float(d.mean() + 1.96 * d.std())])
    print(f"  angle IMU - angle vrai, personne {p} : biais {d.mean():+.1f}°, limites d'accord [{d.mean()-1.96*d.std():+.1f} ; {d.mean()+1.96*d.std():+.1f}]°")
np.savez_compressed(os.path.join(RESULTATS, "angles_test.npz"), **{f"p{p}": np.concatenate(v)[::5].astype(np.float32) for p, v in ecarts.items()})

# ---- 5. Export : fichier relu par le simulateur, en-tête C pour la carte ------------------------------------------
sauve = dict(seuils=np.array([seuils[k] for k in ("a_min", "t_min", "activite", "k_hors", "v_autre")], np.float32))
for v in "BC":
    for k, val in q[v].items():
        sauve[f"{v}_{k}"] = np.asarray(val)
np.savez(os.path.join(RESULTATS, "modele_final.npz"), **sauve)
i_auto = int(np.flatnonzero(app & (y == CORRECTE) & (jeu["C"][:, 4] > 0.5))[0])       # une fenêtre CORRECTE d'entraînement
auto = (jeu["C"][i_auto], M.predire_int8(q["C"], jeu["C"][i_auto:i_auto + 1])[0][0])
version = export.ecrire_model_h(q["B"], q["C"], seuils, infos=f"gestes {SOURCE}, graine {GRAINE}, test sur personnes {E.TEST_CAHIER[SOURCE]}", autotest=auto)
bilan["version"] = version

# ---- 6. Test en flux : verdict par répétition, retard, fausses actions en continu ----------------------------------
modele = DEC.charger_modele()
from movewise.simulateur import temps_calcul_carte
t_calcul = temps_calcul_carte()                                      # temps de calcul mesuré sur l'ATmega328P simulé (si disponible)
personnes = {p["id"]: p for p in D.creer_jeu(SOURCE, 0)[0]}
bilan["flux"] = {}
for mode in "ABC":
    paires, orphelins, manques = [], [], []
    for f in flux:
        if f["personne"] in E.TEST_CAHIER[SOURCE] and f["classe_serie"] != REPOS:
            v, _ = DEC.rejouer_en_flux(modele, f, mode); a, o, m = DEC.associer(v, f, t_calcul=t_calcul[mode])
            paires += a; orphelins += o; manques += m
    pa = np.array(paires)
    exo = pa[:, 0] != AUTRE
    exercices_sans_verdict = sum(1 for c in manques if c != AUTRE)            # un exercice sans verdict compte comme une erreur
    bilan["flux"][mode] = dict(n=int(len(pa)), justesse_exercice=float(np.sum(pa[exo, 0] == pa[exo, 1]) / (exo.sum() + exercices_sans_verdict)),
                               exercices_sans_verdict=int(exercices_sans_verdict), retard_median_s=float(np.median(pa[exo, 2])),
                               retard_p95_s=float(np.percentile(pa[exo, 2], 95)), sans_verdict=int(len(manques)), verdicts_en_trop=int(len(orphelins)),
                               correctes_vraies=int(np.sum(pa[:, 0] == CORRECTE) + sum(1 for c in manques if c == CORRECTE)),
                               correctes_comptees=int(np.sum(pa[:, 1] == CORRECTE) + sum(1 for t, c in orphelins if c == CORRECTE)))
    b = bilan["flux"][mode]
    print(f"  flux mode {mode} : verdict juste {100*b['justesse_exercice']:5.1f} % des répétitions | retard médian après la fin vraie du geste {1000*b['retard_median_s']:+5.0f} ms "
          f"(p95 {1000*b['retard_p95_s']:+5.0f}) | correctes comptées {b['correctes_comptees']} / vraies {b['correctes_vraies']}")
# 10 minutes en continu SANS exercice : repos et autres mouvements. Combien de fausses « bonnes répétitions » ?
rng = np.random.default_rng(7)
bilan["fausses_actions"] = {}
for mode in "ABC":
    fausses_vertes = fausses_oranges = 0; duree = 0.0
    for pid in E.TEST_CAHIER[SOURCE]:
        rng = np.random.default_rng(100 + pid)
        programme = []
        for _ in range(30):
            programme += [-rng.uniform(8, 16), (AUTRE, None)]
        f = D.creer_flux(personnes[pid], programme, rng); duree += len(f["brut"]) / FE
        v, _ = DEC.rejouer_en_flux(modele, f, mode)
        fausses_vertes += sum(1 for k, c, _ in v if c == CORRECTE); fausses_oranges += sum(1 for k, c, _ in v if c in (AMPLITUDE, RAPIDE))
    bilan["fausses_actions"][mode] = dict(minutes=duree / 60, vertes=fausses_vertes, oranges=fausses_oranges,
                                          par_10_min=(fausses_vertes + fausses_oranges) / (duree / 600))
    print(f"  {duree/60:.1f} min sans exercice, mode {mode} : {fausses_vertes} LED vertes et {fausses_oranges} LED oranges à tort "
          f"-> {bilan['fausses_actions'][mode]['par_10_min']:.1f} fausses actions / 10 min")

# ---- 7. Flux de test pour la vérification C = Python --------------------------------------------------------------
os.makedirs(os.path.join(RACINE, "tests"), exist_ok=True)
flux_test = [f for f in flux if f["personne"] in E.TEST_CAHIER[SOURCE]]
with open(os.path.join(RACINE, "tests", "flux_test.bin"), "wb") as fichier:
    for f in flux_test:
        fichier.write(np.int32(len(f["brut"])).tobytes()); fichier.write(f["brut"].astype("<i2").tobytes())
json.dump(bilan, open(os.path.join(RESULTATS, "modele_final.json"), "w", encoding="utf-8"), indent=1)
print(f"Modèle version {version} exporté (model.h, modele_final.npz) en {time.time() - t0:.0f} s")
