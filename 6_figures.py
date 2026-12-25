"""Étape 6 — Les figures du rapport et le tableau de bilan, à partir des fichiers de resultats/.

Usage : python 6_figures.py     -> figures/*.png et resultats/bilan.md
Couleurs : (A) bleu, (B) orange, (C) vert d'eau — toujours les mêmes, avec le nom écrit à côté des courbes.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from movewise import donnees as D, physique as P, modele as M
from movewise.config import *

COUL = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
NOM = {"A": "(A) règles seules", "B": "(B) IA seule", "C": "(C) IA + physique"}
ENCRE, GRIS, GRILLE = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRIS, "axes.labelcolor": ENCRE, "text.color": ENCRE, "xtick.color": GRIS,
                     "ytick.color": GRIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRILLE,
                     "grid.linewidth": 1, "axes.axisbelow": True, "figure.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
os.makedirs(FIGURES, exist_ok=True)
lire = lambda nom: json.load(open(os.path.join(RESULTATS, nom), encoding="utf-8"))
etudes = {s: lire(f"etude_{s}.json") for s in ("rehab", "minjerk") if os.path.exists(os.path.join(RESULTATS, f"etude_{s}.json"))}
final, budgets, cpy = lire("modele_final.json"), lire("budgets_avr.json"), lire("c_vs_python.json")
TITRE_SOURCE = {"rehab": "Gestes réels (REHAB24-6, 8 personnes)", "minjerk": "Gestes simulés par le jerk minimal (6 personnes)"}


def moyennes(etude, mesure="rappel_moyen"):
    "Pour chaque variante et chaque fraction : moyenne sur les personnes, puis moyenne et écart type sur les graines."
    sortie = {}
    for v in "ABC":
        for fr in (0.25, 0.5, 1.0):
            par_graine = {}
            for l in etude["lignes"]:
                if l["variante"] == v and l["fraction"] == fr:
                    par_graine.setdefault(l["graine"], []).append(l[mesure])
            vals = [np.mean(x) for x in par_graine.values()]
            sortie[(v, fr)] = (float(np.mean(vals)), float(np.std(vals)), len(vals))
    return sortie


# ---- Figure 1 : courbe d'apprentissage ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, len(etudes), figsize=(6.2 * len(etudes), 4.2), sharey=True)
for ax, (source, etude) in zip(np.atleast_1d(axs), etudes.items()):
    m = moyennes(etude)
    for v in "ABC":
        x = [25, 50, 100]; y = [100 * m[(v, f)][0] for f in (0.25, 0.5, 1.0)]; e = [100 * m[(v, f)][1] for f in (0.25, 0.5, 1.0)]
        ax.errorbar(x, y, yerr=e, color=COUL[v], lw=2, capsize=3, marker="o", ms=8, mec="white", mew=2, label=NOM[v])
        ax.annotate(f"{NOM[v][:3]} {y[-1]:.1f} %", (100, y[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=ENCRE, fontsize=10)
    ax.set_xticks([25, 50, 100]); ax.set_xlim(18, 128); ax.set_xlabel("Part des répétitions d'entraînement utilisée (%)")
    ax.set_title(TITRE_SOURCE[source], fontsize=11, loc="left")
np.atleast_1d(axs)[0].set_ylabel("Rappel moyen des 5 classes (%)\npersonnes jamais vues")
fig.suptitle("Avec ou sans physique : rappel moyen en laissant une personne de côté (5 graines, barres = écart type)", fontsize=12, x=0.01, ha="left")
fig.savefig(os.path.join(FIGURES, "1_courbe_apprentissage.png")); plt.close(fig)

# ---- Figure 2 : rappel par classe (100 % des données) ---------------------------------------------------------------
etude = etudes["rehab"]
fig, ax = plt.subplots(figsize=(9, 4))
for i, v in enumerate("ABC"):
    r = np.nanmean([l["rappels"] for l in etude["lignes"] if l["variante"] == v and l["fraction"] == 1.0], axis=0) * 100
    barres = ax.bar(np.arange(5) + (i - 1) * 0.27, r, width=0.24, color=COUL[v], label=NOM[v])
    for b, val in zip(barres, r):
        ax.text(b.get_x() + b.get_width() / 2, val + 1, f"{val:.0f}", ha="center", fontsize=9, color=ENCRE)
ax.set_xticks(range(5)); ax.set_xticklabels([c.replace("_", "\n") for c in CLASSES]); ax.set_ylim(0, 108); ax.set_ylabel("Rappel (%)")
ax.grid(axis="x", visible=False); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
ax.set_title("Rappel par classe, gestes réels, personnes jamais vues (fenêtres de 2 s)", fontsize=11, loc="left", y=1.14)
fig.savefig(os.path.join(FIGURES, "2_rappel_par_classe.png")); plt.close(fig)

# ---- Figure 3 : justesse par personne, (B) contre (C) ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 3.8))
personnes = sorted({l["personne"] for l in etude["lignes"]})
for j, p in enumerate(personnes):
    val = {v: 100 * np.mean([l["justesse"] for l in etude["lignes"] if l["variante"] == v and l["fraction"] == 1.0 and l["personne"] == p]) for v in "ABC"}
    ax.plot([j, j], [val["B"], val["C"]], color=GRILLE, lw=2, zorder=1)
    for v in "ABC":
        ax.scatter(j, val[v], s=90, color=COUL[v], edgecolor="white", linewidth=2, zorder=2, label=NOM[v] if j == 0 else None)
ax.axhline(85, color=GRIS, lw=1.5, ls=(0, (6, 4))); ax.text(len(personnes) - 0.45, 85.6, "cible 85 %", color=GRIS, fontsize=9, ha="right")
ax.set_xticks(range(len(personnes))); ax.set_xticklabels([f"personne {p}" for p in personnes], fontsize=9); ax.set_ylabel("Justesse (%)")
ax.grid(axis="x", visible=False); ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.set_title("Chaque personne testée sans avoir été vue à l'entraînement", fontsize=11, loc="left", y=1.13)
fig.savefig(os.path.join(FIGURES, "3_justesse_par_personne.png")); plt.close(fig)

# ---- Figure 4 : robustesse ---------------------------------------------------------------------------------------------
rob = final["robustesse"]; noms = list(rob)
fig, ax = plt.subplots(figsize=(8.6, 4.6))
for i, v in enumerate("ABC"):
    val = [100 * rob[n][v] for n in noms]
    b = ax.barh(np.arange(len(noms)) + (i - 1) * 0.27, val, height=0.24, color=COUL[v], label=NOM[v])
    for y, x in zip(np.arange(len(noms)) + (i - 1) * 0.27, val):
        ax.text(x + 0.8, y, f"{x:.0f}", va="center", fontsize=9, color=ENCRE)
ax.set_yticks(range(len(noms))); ax.set_yticklabels(noms); ax.invert_yaxis(); ax.set_xlim(0, 104); ax.set_xlabel("Justesse sur les 2 personnes de test (%), modèle int8 inchangé")
ax.axvline(85, color=GRIS, lw=1.5, ls=(0, (6, 4))); ax.grid(axis="y", visible=False); ax.text(85, -0.62, "cible 85 %", color=GRIS, fontsize=9, ha="center")
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0))
ax.set_title("Robustesse : mêmes gestes, capteur ou bras modifié", fontsize=11, loc="left", y=1.1)
fig.savefig(os.path.join(FIGURES, "4_robustesse.png")); plt.close(fig)

# ---- Figure 5 : accord des angles IMU / vérité (Bland-Altman) -------------------------------------------------------------
z = np.load(os.path.join(RESULTATS, "angles_test.npz"))
fig, axs = plt.subplots(1, len(z.files), figsize=(5.6 * len(z.files), 3.8), sharey=True)
for ax, cle in zip(np.atleast_1d(axs), z.files):
    v = z[cle][::4]; moy, dif = v.mean(1), v[:, 1] - v[:, 0]
    ax.scatter(moy, dif, s=6, color=COUL["A"], alpha=0.35, linewidths=0)
    b, s = dif.mean(), dif.std()
    for y, t in ((b, f"biais {b:+.1f}°"), (b + 1.96 * s, f"+1,96 σ : {b + 1.96 * s:+.1f}°"), (b - 1.96 * s, f"-1,96 σ : {b - 1.96 * s:+.1f}°")):
        ax.axhline(y, color=GRIS, lw=1.5, ls=(0, (6, 4))); ax.text(ax.get_xlim()[1] if False else moy.max(), y + 0.5, t, ha="right", fontsize=9, color=ENCRE)
    ax.set_title(f"Personne {cle[1:]} (test)", fontsize=11, loc="left"); ax.set_xlabel("Moyenne des deux angles (°)")
np.atleast_1d(axs)[0].set_ylabel("Angle IMU − angle vrai (°)")
fig.suptitle("Accord entre l'angle calculé par la carte (gravité + gyroscope) et l'angle vrai du bras", fontsize=12, x=0.01, ha="left")
fig.savefig(os.path.join(FIGURES, "5_bland_altman.png")); plt.close(fig)

# ---- Figure 6 : les gestes réels suivent-ils le jerk minimal ? -------------------------------------------------------------
gab = D.charger_rehab()
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4))
s = np.linspace(0, 1, 200)
for g in gab:
    i = int(np.argmax(g["theta_f"])); t = np.arange(i + 1) / D.FI
    u = (g["theta_f"][: i + 1] - g["repos"]) / g["amplitude"]
    if g["duree_montee"] > 0:
        i10 = np.argmax(u >= 0.1); t0 = t[i10] - P.S10 * g["duree_montee"]
        axs[0].plot((t - t0) / g["duree_montee"], u, color=COUL["A"], lw=0.8, alpha=0.25)
axs[0].plot(s, P.jerk_minimal(s), color=ENCRE, lw=2); axs[0].annotate("jerk minimal\n10s³ − 15s⁴ + 6s⁵", (0.62, P.jerk_minimal(0.62)), xytext=(0.72, 0.35), color=ENCRE, fontsize=10, arrowprops=dict(arrowstyle="-", color=GRIS))
axs[0].set_xlim(-0.3, 1.5); axs[0].set_ylim(-0.05, 1.08); axs[0].set_xlabel("Temps normalisé s = t / T"); axs[0].set_ylabel("Montée normalisée (0 = repos, 1 = sommet)")
axs[0].set_title("88 montées réelles (bleu) et le modèle (noir)", fontsize=11, loc="left")
r = np.array([g["r"] for g in gab if g["r"] > 0])
axs[1].hist(r, bins=np.arange(1.2, 4.01, 0.15), color=COUL["A"], rwidth=0.9)
haut = axs[1].get_ylim()[1] * 1.12; axs[1].set_ylim(0, haut)
axs[1].axvline(1.875, color=GRIS, lw=1.5, ls=(0, (6, 4))); axs[1].text(1.84, haut * 0.93, "jerk minimal\n1,875", color=ENCRE, fontsize=10, ha="right")
axs[1].axvline(np.median(r), color=GRIS, lw=1.5, ls=(0, (6, 4))); axs[1].text(np.median(r) + 0.04, haut * 0.93, f"médiane réelle\n{np.median(r):.2f}".replace(".", ","), color=ENCRE, fontsize=10)
axs[1].set_xlabel("r = vitesse maximale × T / A (sans dimension)"); axs[1].set_ylabel("Nombre de répétitions"); axs[1].grid(axis="x", visible=False)
axs[1].set_title("Le rapport r des gestes réels", fontsize=11, loc="left")
fig.suptitle("L'hypothèse du jerk minimal, confrontée aux abductions réelles de REHAB24-6", fontsize=12, x=0.01, ha="left")
fig.savefig(os.path.join(FIGURES, "6_jerk_minimal_reel.png")); plt.close(fig)

# ---- Figure 7 : matrices de confusion du modèle final (2 personnes de test) ----------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
courts = ["correcte", "amplitude\ninsuffisante", "trop\nrapide", "repos", "autre"]
for ax, (cle, titre) in zip(axs, (("A", NOM["A"]), ("B_int8", NOM["B"] + " — int8"), ("C_int8", NOM["C"] + " — int8"))):
    c = np.array(final["test"][cle]["confusion"]); pct = 100 * c / c.sum(1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            if c[i, j]:
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", color="white" if pct[i, j] > 55 else ENCRE, fontsize=10)
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(courts, fontsize=8); ax.set_yticklabels(courts if ax is axs[0] else [], fontsize=8)
    ax.grid(False); ax.set_title(f"{titre} : {100 * final['test'][cle]['justesse']:.1f} %", fontsize=11, loc="left"); ax.set_xlabel("classe prédite")
axs[0].set_ylabel("classe vraie")
fig.suptitle("Matrices de confusion (% par ligne) sur les 2 personnes de test jamais vues", fontsize=12, x=0.01, ha="left")
fig.savefig(os.path.join(FIGURES, "7_confusions.png")); plt.close(fig)

# ---- Bilan chiffré (resultats/bilan.md) : c'est lui qui remplit la colonne « Mesuré » du cahier des charges -----------------
L = ["# Bilan chiffré (généré par 6_figures.py)", ""]
for source, etude in etudes.items():
    m = moyennes(etude); mj = moyennes(etude, "justesse")
    L += [f"## Étude comparative — {TITRE_SOURCE[source]}", "",
          f"{etude['n_fenetres']} fenêtres de 2 s ; une personne laissée de côté à tour de rôle ; 5 graines (moyenne ± écart type entre graines).", "",
          "| Données d'entraînement | (A) règles | (B) IA seule | (C) IA + physique | (C) − (B) |", "|---|---|---|---|---|"]
    for fr in (0.25, 0.5, 1.0):
        d = 100 * (m[("C", fr)][0] - m[("B", fr)][0])
        L.append(f"| {int(100 * fr)} % — rappel moyen | " + " | ".join(f"{100 * m[(v, fr)][0]:.1f} ± {100 * m[(v, fr)][1]:.1f} %" for v in "ABC") + f" | {d:+.1f} points |")
    L.append("| 100 % — justesse | " + " | ".join(f"{100 * mj[(v, 1.0)][0]:.1f} ± {100 * mj[(v, 1.0)][1]:.1f} %" for v in "ABC") + f" | {100 * (mj[('C', 1.0)][0] - mj[('B', 1.0)][0]):+.1f} points |")
    mc = etude["mcnemar_B_C"]; n = etude["n_fenetres"]; y = np.array(etude["y"])
    L += ["", f"McNemar (B) contre (C), mêmes fenêtres (graine 0, 100 %) : (B) seule juste sur {mc['b']} fenêtres, (C) seule juste sur {mc['c']}, p = {mc['p']:.2g}. "
          "Les fenêtres se recouvrent de 50 % : elles ne sont pas indépendantes, ce p est donc trop optimiste.", "",
          "Verdict par répétition (vote des fenêtres d'une même répétition, graine 0) : " +
          " ; ".join(f"{NOM[v]} {100 * etude['par_repetition'][v]['justesse_exercice']:.1f} %" for v in "ABC") + f" (n = {etude['par_repetition']['A']['n']} gestes).", ""]
t = final["test"]
L += ["## Modèle final — 2 personnes réservées au test (jamais vues), gestes réels", "",
      "| Mesure | (A) règles | (B) IA seule | (C) IA + physique |", "|---|---|---|---|",
      "| Justesse par fenêtre, flottant | " + " | ".join(f"{100 * t[k]['justesse']:.1f} %" for k in ("A", "B", "C")) + " |",
      "| Justesse par fenêtre, **int8** | — | " + " | ".join(f"{100 * t[k]['justesse']:.1f} % [{100 * t[k]['wilson'][0]:.1f} ; {100 * t[k]['wilson'][1]:.1f}]" for k in ("B_int8", "C_int8")) + " |",
      "| Écart flottant → int8 | — | " + " | ".join(f"{100 * (t[k]['justesse'] - t[k + '_int8']['justesse']):+.1f} point" for k in ("B", "C")) + " |",
      "| Verdict juste par répétition, en flux | " + " | ".join(f"{100 * final['flux'][v]['justesse_exercice']:.1f} %" for v in "ABC") + " |",
      "| Retard médian du verdict après la fin vraie du geste (p95) | " + " | ".join(f"{1000 * final['flux'][v]['retard_median_s']:+.0f} ms ({1000 * final['flux'][v]['retard_p95_s']:+.0f})" for v in "ABC") + " |",
      "| Répétitions correctes comptées / vraies | " + " | ".join(f"{final['flux'][v]['correctes_comptees']} / {final['flux'][v]['correctes_vraies']}" for v in "ABC") + " |",
      "| Fausses actions sans exercice (par 10 min) | " + " | ".join(f"{final['fausses_actions'][v]['par_10_min']:.1f}" for v in "ABC") + " |",
      f"| Paramètres du réseau | — | {final['parametres']['B']} | {final['parametres']['C']} |", "",
      f"Intervalle entre crochets : Wilson à 95 % sur {final['n_test']} fenêtres (optimiste, car les fenêtres se recouvrent).", "",
      f"Références du cahier : arbre de décision (profondeur 6, {final['references']['arbre']['noeuds']} nœuds) {100 * final['references']['arbre']['justesse']:.1f} % ; "
      f"MLP 24 → 32 → 16 → 5 ({final['references']['mlp_large']['parametres']} paramètres) {100 * final['references']['mlp_large']['justesse']:.1f} %.", "",
      "### Robustesse (justesse par fenêtre, int8, 2 personnes de test)", "", "| Essai | (A) | (B) | (C) |", "|---|---|---|---|"]
L += [f"| {n} | " + " | ".join(f"{100 * rob[n][v]:.1f} %" for v in "ABC") + " |" for n in noms]
L += ["", "### Accord angle IMU / angle vrai (Bland-Altman)", ""]
L += [f"- personne {p} : biais {v['biais']:+.1f}°, limites d'accord [{v['limites'][0]:+.1f}° ; {v['limites'][1]:+.1f}°]" for p, v in final["bland_altman"].items()]
L += ["", "## Budgets TinyML — ATmega328P (Arduino Uno), cœur embarqué compilé par avr-gcc et exécuté dans simavr", "",
      "| Grandeur | Cible du cahier | (B) IA seule | (C) IA + physique | Outil |", "|---|---|---|---|---|",
      "| Flash (cœur embarqué) | ≤ 25,6 Ko (80 %) | " + " | ".join(f"{budgets[v]['flash_octets']} o ({100 * budgets[v]['flash_octets'] / 32256:.1f} %)" for v in "BC") + " | avr-size |",
      "| RAM (globales + pile mesurée) | ≤ 1 536 o (75 %) | " + " | ".join(f"{budgets[v]['ram_statique_octets']} + {budgets[v]['pile_octets']} = {budgets[v]['ram_statique_octets'] + budgets[v]['pile_octets']} o ({100 * (budgets[v]['ram_statique_octets'] + budgets[v]['pile_octets']) / 2048:.1f} %)" for v in "BC") + " | avr-size + pile peinte |",
      "| Temps d'inférence (réseau int8) | ≤ 20 ms | " + " | ".join(f"{budgets[v]['reseau_max_us'] / 1000:.1f} ms" for v in "BC") + " | simavr, minuterie 1 |",
      "| Descripteurs d'une fenêtre | — | " + " | ".join(f"{budgets[v]['descripteurs_max_us'] / 1000:.2f} ms" for v in "BC") + " | simavr |",
      "| Un échantillon (filtre + machine à états) | < 20 ms (période) | " + " | ".join(f"{budgets[v]['pas_moyen_us'] / 1000:.2f} ms en moyenne, {budgets[v]['pas_max_us'] / 1000:.1f} ms au pire" for v in "BC") + " | simavr |",
      "| Mêmes classes que Python sur l'AVR simulé | oui | " + " | ".join("oui" if budgets[v]["memes_classes_que_python"] else "NON" for v in "BC") + " | 4_budgets_avr.py |", "",
      "Ces mesures portent sur le cœur embarqué seul (filtre, machine à états, descripteurs, réseau). Le noyau Arduino, Wire (I2C), Servo et Serial "
      "s'y ajoutent sur la vraie carte : à mesurer avec l'IDE Arduino (hypothèse : + 5 à 7 Ko de Flash, + 350 à 450 o de RAM).", "",
      "## Vérification C = Python (code de la carte compilé pour PC)", "",
      f"{cpy['fenetres']} fenêtres de {cpy['flux']} flux : même classe dans {100 * cpy['accord_B']:.2f} % des cas pour (B) et {100 * cpy['accord_C']:.2f} % pour (C) ; "
      f"{cpy['repetitions_au_meme_echantillon']} fins de répétition sur {cpy['repetitions_python']} détectées au même échantillon ; écart maximal sur l'angle {cpy['ecart_max_angle_deg']:.4f}°.", ""]
open(os.path.join(RESULTATS, "bilan.md"), "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))
