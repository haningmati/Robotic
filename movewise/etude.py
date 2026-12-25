"""Étude comparative du guide : (A) règles seules, (B) IA seule, (C) IA + physique.

Question fixée AVANT les expériences : « la variante (C) a-t-elle un meilleur rappel moyen que (B) sur des personnes
jamais vues, surtout avec peu de données d'entraînement ? »
Critère : écart de rappel moyen (C) - (B) en laissant une personne de côté à tour de rôle, moyenné sur 5 graines ;
on parle de gain seulement si l'écart dépasse sa dispersion entre graines. La réponse peut être non.
Mêmes données, même découpage par personne, même réseau (une couche cachée de 16 neurones) pour (B) et (C).
"""
import numpy as np
from . import donnees as D, chaine as CH, modele as M
from .config import CLASSES, REPOS, AUTRE

TEST_CAHIER = {"rehab": (8, 9), "minjerk": (5, 6)}       # les 2 personnes réservées au test dès le départ (cahier, section 4)


def preparer(source="rehab", graine=0, modifier_montage=None, bras_gauche=False):
    "Fabrique le jeu de données, le passe dans la chaîne embarquée, renvoie un tableau par fenêtre."
    personnes, flux = D.creer_jeu(source, graine) if modifier_montage is None else _jeu_modifie(source, graine, modifier_montage)
    if bras_gauche:                                      # même montage sur l'autre bras : le geste est vu dans un miroir
        for f in flux:
            f["brut"] = (f["brut"].astype(np.int32) * np.array([1, -1, 1, -1, 1, -1])).clip(-32768, 32767).astype(np.int16)
    rejeux = [CH.rejouer(f) for f in flux]
    cat = lambda k: np.concatenate([r[k] for r in rejeux])
    n = [len(r["y"]) for r in rejeux]
    jeu = dict(B=cat("B"), C=cat("C"), y=cat("y").astype(int), evenement=cat("evenement"),
               personne=np.concatenate([[f["personne"]] * k for f, k in zip(flux, n)]),
               flux=np.concatenate([[i] * k for i, k in enumerate(n)]),
               classe_evenement={(i, j): e["classe"] for i, f in enumerate(flux) for j, e in enumerate(f["evenements"])},
               source=source,
               # exemples supplémentaires pour le modèle final : descripteurs (C) à l'instant d'une fin de répétition
               C_fin=cat("C_fin"), y_fin=cat("y_fin").astype(int),
               personne_fin=np.concatenate([[f["personne"]] * len(r["y_fin"]) for f, r in zip(flux, rejeux)]))
    return jeu, flux, rejeux


def _jeu_modifie(source, graine, modifier):
    "Même jeu (mêmes gestes), mais avec un capteur modifié : sert aux tests de robustesse."
    creer = D.creer_personne

    def creer_modifiee(*a, **k):
        p = creer(*a, **k); modifier(p["montage"]); return p
    D.creer_personne = creer_modifiee
    try:
        return D.creer_jeu(source, graine)
    finally:
        D.creer_personne = creer


def _sous_echantillon(jeu, masque, fraction, rng):
    "Garde une fraction des répétitions d'entraînement (toutes les fenêtres d'une répétition restent ensemble)."
    if fraction >= 1.0:
        return masque
    garde = np.zeros(len(masque), bool); idx = np.flatnonzero(masque)
    cles = jeu["flux"][idx].astype(np.int64) * 1000 + jeu["evenement"][idx]
    avec = jeu["evenement"][idx] >= 0
    uniques = np.unique(cles[avec]); choisies = rng.choice(uniques, max(5, int(round(fraction * len(uniques)))), replace=False)
    garde[idx[avec & np.isin(cles, choisies)]] = True
    sans = idx[~avec]; garde[rng.choice(sans, max(5, int(round(fraction * len(sans)))), replace=False)] = True
    return garde


def entrainer_variantes(jeu, entrainement, graine, fraction=1.0, fins_de_repetition=None):
    """Règle les seuils de (A) et entraîne (B) et (C) sur les fenêtres désignées. Validation : 15 % des séries.
    fins_de_repetition (masque sur jeu['C_fin']) : pour le modèle final seulement, (C) apprend aussi sur les fenêtres
    qui se terminent exactement à la fin d'une répétition, car c'est à cet instant que la carte rend son verdict."""
    rng = np.random.default_rng(1000 + graine)
    entrainement = _sous_echantillon(jeu, entrainement, fraction, rng)
    series = np.unique(jeu["flux"][entrainement])
    val = entrainement & np.isin(jeu["flux"], rng.choice(series, max(2, len(series) * 15 // 100), replace=False))
    app = entrainement & ~val
    y = jeu["y"]
    seuils = M.regler_seuils(jeu["C"][entrainement], y[entrainement])
    mb = M.MLP(24, graine=graine).entrainer(jeu["B"][app], y[app], jeu["B"][val], y[val])
    Xc, yc = jeu["C"][app], y[app]
    if fins_de_repetition is not None:
        Xc = np.concatenate([Xc, jeu["C_fin"][fins_de_repetition]]); yc = np.concatenate([yc, jeu["y_fin"][fins_de_repetition]])
    mc = M.MLP(10, graine=graine).entrainer(Xc, yc, jeu["C"][val], y[val])
    return seuils, mb, mc, int(entrainement.sum())


def predire_variantes(jeu, masque, seuils, mb, mc):
    return dict(A=M.regles(jeu["C"][masque], seuils), B=mb.predire(jeu["B"][masque]), C=mc.predire(jeu["C"][masque]))


def une_personne_de_cote(jeu, graines=range(5), fractions=(0.25, 0.5, 1.0), journal=print):
    "Laisse chaque personne de côté à tour de rôle. Renvoie toutes les mesures, et les prédictions à 100 % (graine 0)."
    personnes = sorted(set(jeu["personne"].tolist())); y = jeu["y"]
    lignes, predictions = [], {v: np.full(len(y), -1) for v in "ABC"}
    for graine in graines:
        for fraction in fractions:
            for p in personnes:
                test = jeu["personne"] == p
                seuils, mb, mc, n_app = entrainer_variantes(jeu, ~test, graine, fraction)
                pred = predire_variantes(jeu, test, seuils, mb, mc)
                for v in "ABC":
                    r = M.rappels(y[test], pred[v])
                    lignes.append(dict(graine=graine, fraction=fraction, personne=int(p), variante=v, n_app=n_app,
                                       justesse=float(np.mean(pred[v] == y[test])), rappel_moyen=float(np.nanmean(r)),
                                       rappels=[float(x) for x in r]))
                    if graine == 0 and fraction == 1.0:
                        predictions[v][test] = pred[v]
            if journal:
                res = {v: np.mean([l["rappel_moyen"] for l in lignes if l["graine"] == graine and l["fraction"] == fraction and l["variante"] == v]) for v in "ABC"}
                journal(f"  {jeu['source']:8s} graine {graine} fraction {fraction:4.2f} : rappel moyen A {res['A']:.3f}  B {res['B']:.3f}  C {res['C']:.3f}")
    return lignes, predictions


def bilan_par_repetition(jeu, masque, pred):
    "Verdict par répétition (vote des fenêtres) : justesse sur les répétitions, et répétitions correctes comptées."
    idx = np.flatnonzero(masque)
    v = M.verdicts(jeu["evenement"][idx], pred, jeu["flux"][idx])
    vrai = np.array([jeu["classe_evenement"][k] for k in v]); dit = np.array([v[k] for k in v])
    reps = vrai != AUTRE
    return dict(n=int(len(vrai)), justesse=float(np.mean(vrai == dit)), justesse_exercice=float(np.mean(vrai[reps] == dit[reps])),
                correctes_vraies=int(np.sum(vrai == 0)), correctes_comptees=int(np.sum(dit == 0)),
                autres_pris_pour_correctes=int(np.sum((vrai == AUTRE) & (dit == 0))), vrai=vrai.tolist(), dit=dit.tolist())
