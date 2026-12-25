"""La décision en temps réel : ce que l'Arduino fait de chaque fenêtre et de chaque fin de répétition.

Trois modes, pour comparer en direct dans le simulateur :
  "C" : IA + physique. La machine à états signale la fin de la répétition ; le réseau (C) rend aussitôt son verdict
        (s'il répond REPOS alors qu'un geste vient de finir, les seuils physiques A_min et T_min tranchent).
  "B" : IA seule, comme dans le cahier des charges d'origine. Une décision par fenêtre ; le verdict d'une répétition
        est le vote de ses fenêtres, connu seulement quand une fenêtre REPOS arrive.
  "A" : règles seules (seuils sur A et T) à la fin de la répétition.
Règles du cahier : CORRECTE -> LED verte + bip (compteur + 1) ; AMPLITUDE_INSUFFISANTE ou TROP_RAPIDE -> LED orange ;
REPOS / AUTRE -> aucune action ; confiance sous le seuil -> AUTRE.
"""
import os
import numpy as np
from .chaine import ChaineArduino
from .config import RESULTATS, CORRECTE, AMPLITUDE, RAPIDE, REPOS, AUTRE, FE
from . import modele as M


def charger_modele(chemin=None):
    "Relit le modèle final (poids int8 des réseaux B et C, seuils des règles, temps de calcul mesuré sur l'AVR)."
    z = np.load(chemin or os.path.join(RESULTATS, "modele_final.npz"), allow_pickle=False)
    q = {}
    for v in "BC":
        q[v] = {k: z[f"{v}_{k}"] for k in ("mu", "k_entree", "W1", "b1", "W2", "b2")}
        q[v].update(m1=int(z[f"{v}_m1"]), d1=int(z[f"{v}_d1"]), s_sortie=np.float32(z[f"{v}_s_sortie"]))
    seuils = dict(zip(["a_min", "t_min", "activite", "k_hors", "v_autre"], z["seuils"].tolist()))
    return dict(B=q["B"], C=q["C"], seuils=seuils)


class Decideur:
    def __init__(self, modele, mode="C"):
        self.modele, self.mode = modele, mode
        self.chaine = ChaineArduino()
        self.serie = []                      # mode B : classes des fenêtres actives consécutives
        self.compteur = {CORRECTE: 0, AMPLITUDE: 0, RAPIDE: 0, AUTRE: 0}
        self.derniere_fenetre = (REPOS, 1.0)

    def _classer(self, variante):
        "Appelle le classifieur demandé sur les descripteurs disponibles à cet instant."
        if variante == "A":
            c = int(M.regles(np.array([self.chaine.descripteurs_c()], np.float32), self.modele["seuils"])[0]); return c, 1.0
        f = self.chaine.descripteurs_b() if variante == "B" else self.chaine.descripteurs_c()
        c, conf, _ = M.predire_int8(self.modele[variante], np.array([f], np.float32))
        return int(c[0]), float(conf[0])

    def pas(self, brut):
        """Traite une mesure. Renvoie un dictionnaire : 'fenetre' = (classe, confiance) à chaque fin de fenêtre,
        'verdict' = (classe, confiance) quand une répétition est jugée, 'fin_montee' = True à la fin d'une montée."""
        ch = self.chaine
        s = ch.pas_sans_rotation(brut)       # le pas, sans changer de bloc : les descripteurs restent lisibles
        sortie = {}
        if "fin_montee" in s:
            sortie["fin_montee"] = True
        if "fenetre" in s:
            c, conf = self._classer(self.mode)
            self.derniere_fenetre = (c, conf); sortie["fenetre"] = (c, conf)
            if self.mode == "B":                                   # vote des fenêtres, verdict à la première fenêtre REPOS
                if c != REPOS:
                    self.serie.append(c)
                elif self.serie:
                    compte = np.bincount(self.serie, minlength=5); gagnants = np.flatnonzero(compte == compte.max())
                    verdict = self.serie[-1] if self.serie[-1] in gagnants else int(gagnants[0])
                    self.serie = []; sortie["verdict"] = (verdict, 1.0)
        if "fin_repetition" in s and self.mode in ("A", "C"):      # verdict immédiat, sans attendre la fin de fenêtre
            c, conf = self._classer(self.mode)
            if c == REPOS and self.mode == "C":
                # Contradiction : la machine à états vient de voir un geste complet et le réseau répond REPOS (cela arrive
                # pour un geste très court, noyé dans une fenêtre de repos). On applique alors les seuils physiques.
                c = int(M.regles(np.array([ch.descripteurs_c()], np.float32), self.modele["seuils"])[0]); conf = 1.0
            if c == REPOS:
                c = AUTRE
            sortie["verdict"] = (c, conf)
        ch.rotation_bloc()                   # fin de fenêtre : on passe au bloc suivant (sans effet sinon)
        if "verdict" in sortie and sortie["verdict"][0] in self.compteur:
            self.compteur[sortie["verdict"][0]] += 1
        return sortie


def rejouer_en_flux(modele, flux, mode="C"):
    "Passe un flux dans le décideur. Renvoie les verdicts [(échantillon, classe, confiance)], les fenêtres et l'angle."
    d = Decideur(modele, mode); verdicts, fenetres = [], []
    for k, mesure in enumerate(flux["brut"].tolist()):
        s = d.pas(mesure)
        if "verdict" in s: verdicts.append((k, s["verdict"][0], s["verdict"][1]))
        if "fenetre" in s: fenetres.append((k, s["fenetre"][0], s["fenetre"][1]))
    return verdicts, fenetres


def fin_vraie(flux, evenement):
    "Instant (s) où l'angle VRAI du bras repasse sous repos + 7° à la fin d'un geste : la fin physique de la répétition."
    from .config import SEUIL_RETOUR_DEG
    a, b = int(evenement["debut"] * FE), min(int(evenement["fin"] * FE) + 25, len(flux["theta"]) - 1)
    haut = np.flatnonzero(flux["theta"][a:b] > flux["repos"] + SEUIL_RETOUR_DEG)
    return (a + haut[-1] + 1) / FE if len(haut) else evenement["fin"]


def associer(verdicts, flux, tolerance=2.5, t_calcul=0.0):
    """Associe chaque verdict à la vraie répétition la plus proche. Renvoie (paires, verdicts sans répétition, répétitions
    sans verdict) : paires = [(classe vraie, classe dite, retard en s)]. Le retard est compté depuis la fin VRAIE du geste
    (angle vrai repassé sous repos + 7°) jusqu'à l'action de la carte (verdict + temps de calcul)."""
    evs = flux["evenements"]; pris = set(); paires, orphelins = [], []
    for k, c, conf in verdicts:
        t = k / FE; meilleur, ecart = None, tolerance
        for i, e in enumerate(evs):
            if i in pris: continue
            d = abs(t - e["fin"]) if not (e["debut"] <= t <= e["fin"]) else 0.0
            if d < ecart: meilleur, ecart = i, d
        if meilleur is None: orphelins.append((t, c))
        else:
            pris.add(meilleur); paires.append((evs[meilleur]["classe"], c, t + t_calcul - fin_vraie(flux, evs[meilleur])))
    manques = [e["classe"] for i, e in enumerate(evs) if i not in pris]
    return paires, orphelins, manques
