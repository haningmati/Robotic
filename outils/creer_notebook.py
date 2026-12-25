"""Fabrique MoveWise_simulation.ipynb (même forme que le TP « Voir, entendre, décider ») et l'exécute.
Usage : python outils/creer_notebook.py     (MOVEWISE_SANS_ECRAN=1 est positionné pour l'exécution automatique)"""
import os, sys
import nbformat as nbf
from nbclient import NotebookClient

racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t.strip("\n")))
code = lambda t: C.append(nbf.v4.new_code_cell(t.strip("\n")))

md(r"""
# MoveWise Coach — voir, mesurer, décider : la rééducation simulée en temps réel
### Projet TinyMLOps — groupe G3 AetherX — 4e année IA — ESPRIT

**Le principe.** Un capteur MPU-6050 (virtuel) est fixé sur l'avant-bras d'un patient (virtuel, mais dont les gestes sont
de **vraies** abductions du bras tirées de REHAB24-6). Un Arduino Uno (simulé) lit le capteur 50 fois par seconde, calcule
l'**angle du bras avec la gravité**, suit le geste avec une **machine à états**, et juge chaque répétition avec un réseau
de neurones **int8** de 261 paramètres. Une tourelle (2 servomoteurs) oriente la caméra du Raspberry Pi vers le patient ;
un ultrason vérifie la distance. Tout tourne en temps réel sur votre PC, sans électronique.

| Partie | Ce que vous apprenez | Ce que vous faites | Critère de la fiche d'évaluation |
|---|---|---|---|
| A | les données réelles, la loi « la gravité donne l'angle », le geste lisse | regarder 88 vraies répétitions | choix de l'IA et des données |
| B | le capteur virtuel, le filtre complémentaire, la machine à états | rejouer une série dans la chaîne embarquée | premier scénario simulé |
| C | l'étude (A) règles / (B) IA seule / (C) IA + physique | lire les résultats sur personnes jamais vues | prototype du modèle, première mesure |
| D | int8, mémoire, temps de calcul sur l'ATmega328P | lire les budgets mesurés | critères de réussite mesurables |
| E | le robot complet en direct, les cas limites, la sécurité | piloter le simulateur, mesurer les retards | scénario complet simulé |

**Mode d'emploi.** Exécutez les cellules dans l'ordre (Maj + Entrée). Les calculs longs ont déjà été faits par les scripts
`2_etude_ABC.py`, `3_modele_final.py` et `4_budgets_avr.py` : le notebook relit leurs résultats dans `resultats/`.
Répondez aux **questions d'interprétation** avec les valeurs affichées sur votre écran.
""")
md("## Partie 0 — Préparer le poste")
code(r"""
import os, json, time                                      # fichiers, résultats, mesure du temps
import numpy as np                                         # calcul sur tableaux
import matplotlib.pyplot as plt                            # figures
from movewise import physique as P, donnees as D, chaine as CH, modele as M, decision as DEC, simulateur as S   # le projet
from movewise.config import *                              # constantes du cahier des charges (50 Hz, fenêtres de 2 s, classes...)

plt.rcParams.update({"figure.figsize": (9, 3.2), "font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
BLEU, ORANGE, VERT, GRIS = "#257de0", "#f47230", "#00b894", "#666666"       # (A) bleu, (B) orange, (C) vert d'eau
SANS_ECRAN = os.environ.get("MOVEWISE_SANS_ECRAN") == "1"  # vrai seulement pendant l'exécution automatique du notebook
lire = lambda nom: json.load(open(os.path.join(RESULTATS, nom), encoding="utf-8"))            # relit un fichier de résultats
print("Classes du cahier :", CLASSES)
print("Fichiers de résultats :", sorted(os.listdir(RESULTATS)))
""")
md(r"""
## Partie A — Les données réelles et la physique

> **Objectif pour le projet.** Savoir ce que les données contiennent vraiment, et quelles lois on peut leur appliquer.

**REHAB24-6** : 10 personnes filmées et suivies par capture de mouvement pendant 6 exercices de rééducation, avec pour
chaque répétition une étiquette correct / incorrect donnée selon les consignes d'un kinésithérapeute. Nous utilisons
l'exercice 1, l'**abduction du bras droit** : 88 répétitions de 8 personnes, pour lesquelles les positions de l'épaule, du
coude et du poignet sont disponibles. Il n'y a **pas** de mesures d'accéléromètre : c'est le capteur virtuel (partie B)
qui les fabrique à partir du mouvement réel.

**Deux connaissances physiques** (guide « IA informée ») :
1. *La gravité donne l'angle.* Au repos, l'accéléromètre ne mesure que la pesanteur. Si $a_e$ est la mesure le long de
   l'avant-bras : $\theta = \arccos(-a_e / \lVert a \rVert)$.
2. *Un geste lisse a une forme connue* (jerk minimal) : $\theta(t) = \theta_0 + A\,(10s^3 - 15s^4 + 6s^5)$ avec $s = t/T$.
   On en tire deux indicateurs sans dimension : $r = \dot\theta_{max} T / A$ (1,875 pour un geste lisse) et $e_{mj}$,
   l'écart quadratique entre le geste et cette forme.
""")
code(r"""
gabarits = D.charger_rehab()                               # les 88 répétitions réelles (angles du bras à 200 Hz)
print(len(gabarits), "répétitions réelles,", len({g["personne"] for g in gabarits}), "personnes")
fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
for g in gabarits[:40]:                                    # quelques répétitions : angle de l'avant-bras au cours du temps
    axs[0].plot(np.arange(len(g["theta_f"])) / D.FI, np.degrees(g["theta_f"]), color=BLEU if g["correct"] else ORANGE, lw=0.8, alpha=0.6)
axs[0].set_xlabel("temps (s)"); axs[0].set_ylabel("angle de l'avant-bras (°)"); axs[0].set_title("Répétitions réelles (bleu : correctes, orange : incorrectes)")
s = np.linspace(0, 1, 100); axs[1].plot(s, P.jerk_minimal(s), color="k", lw=2, label="jerk minimal")   # la forme théorique
for g in gabarits[::4]:                                    # montées réelles, ramenées entre 0 et 1
    i = int(np.argmax(g["theta_f"])); u = (g["theta_f"][:i + 1] - g["repos"]) / g["amplitude"]; t = np.arange(i + 1) / D.FI
    t0 = t[np.argmax(u >= 0.1)] - P.S10 * g["duree_montee"]
    axs[1].plot((t - t0) / g["duree_montee"], u, color=BLEU, lw=0.7, alpha=0.4)
axs[1].set_xlim(-0.3, 1.5); axs[1].set_xlabel("s = t / T"); axs[1].set_title("Montées réelles et geste lisse"); axs[1].legend()
r = np.array([g["r"] for g in gabarits]); axs[2].hist(r, bins=20, color=BLEU); axs[2].axvline(1.875, color="k", ls="--")
axs[2].set_xlabel("r = vitesse max x T / A"); axs[2].set_title(f"r réel : médiane {np.median(r):.2f} (geste lisse : 1,875)")
plt.tight_layout(); plt.show()
print(f"Durée médiane d'une montée réelle : {np.median([g['duree_montee'] for g in gabarits]):.2f} s ; e_mj médian : {np.median([g['e_mj'] for g in gabarits]):.3f}")
""")
md(r"""
**Question 1 (interprétation).** Les montées réelles suivent-elles le geste lisse ? Comparez le $r$ médian réel à 1,875.
Qu'en concluez-vous sur l'hypothèse du jerk minimal pour l'élévation latérale (le guide dit bien que c'est une hypothèse) ?

*Votre réponse :*

**Question 2 (interprétation).** Sur le graphique de gauche, les répétitions « incorrectes » ont-elles une amplitude
plus petite ou une durée plus courte que les correctes ? Que vous apprend le script `1_donnees_reelles.py` à ce sujet ?

*Votre réponse :*
""")
md(r"""
## Partie B — Le capteur virtuel et la chaîne embarquée

> **Objectif pour le projet.** Vérifier, avant tout câblage, que la carte retrouve l'angle du bras et découpe les répétitions.

Le **capteur virtuel** (`movewise/physique.py`) calcule ce que mesurerait un MPU-6050 posé sur l'avant-bras :
accélération du capteur moins la pesanteur, vitesse de rotation, puis les défauts réels (biais, bruit, capteur un peu
tourné, saturation, codage sur 16 bits). La **chaîne embarquée** (`movewise/chaine.py`, identique au code C de la carte)
fait ensuite, à chaque mesure :

1. **filtre complémentaire** : le gyroscope suit les mouvements rapides, l'accéléromètre corrige la dérive lente ;
2. **machine à états** repos → montée → descente, avec hystérésis (départ à +12°, retour à +7°) ;
3. à la fin de la montée : amplitude $A$, durée $T$, rapport $r$, écart $e_{mj}$ ;
4. statistiques de la fenêtre de 2 s **en flux** : deux blocs d'une seconde, aucun échantillon gardé en mémoire.
""")
code(r"""
rng = np.random.default_rng(1)                             # hasard reproductible
personnes = D.creer_jeu("rehab", 0, series_par_classe=0)[0]   # les 8 personnes (gestes réels), sans fabriquer les séries
patient = next(p for p in personnes if p["id"] == 8)       # la personne 8 : jamais vue par le modèle final
flux = D.creer_flux(patient, [CORRECTE, AMPLITUDE, RAPIDE, (AUTRE, "torsion"), CORRECTE], rng)   # 5 gestes à la suite
rejeu = CH.rejouer(flux)                                   # ... passés dans la chaîne embarquée, échantillon par échantillon
t = np.arange(len(flux["brut"])) / FE
fig, axs = plt.subplots(3, 1, figsize=(15, 8), sharex=True)
axs[0].plot(t, flux["brut"][:, :3] / ACC_LSB_PAR_G); axs[0].set_ylabel("accélération (g)"); axs[0].legend(["x (le long du bras)", "y", "z"], ncol=3, loc="upper right")
axs[1].plot(t, flux["brut"][:, 3:] / GYR_LSB_PAR_DPS); axs[1].set_ylabel("rotation (°/s)")
axs[2].plot(t, flux["theta"], color=GRIS, lw=4, label="angle vrai"); axs[2].plot(t, rejeu["theta"], color=BLEU, label="angle calculé par la carte")
axs[2].plot(t, rejeu["etat"] * 15, color=ORANGE, lw=1, label="état (0 repos, 15 montée, 30 descente)")
for k, a, duree, r_, e_ in rejeu["fins"]:                  # chaque fin de répétition détectée, avec ses indicateurs
    axs[2].axvline(k / FE, color=VERT, ls=":"); axs[2].text(k / FE + 0.1, 115, f"A={a:.0f}° T={duree:.2f} s\nr={r_:.2f} e_mj={e_:.3f}", fontsize=9)
axs[2].set_ylim(0, 140); axs[2].set_ylabel("angle (°)"); axs[2].set_xlabel("temps (s)"); axs[2].legend(loc="upper left", ncol=3)
plt.tight_layout(); plt.show()
for e in flux["evenements"]:                               # la vérité : ce que le patient a vraiment fait
    print(f"vrai geste : {e['type']:24s} amplitude {e['amplitude']:5.1f}°  durée de montée {e['duree_montee']:.2f} s")
ecart = rejeu["theta"][60:] - flux["theta"][60:]
print(f"angle carte - angle vrai : biais {ecart.mean():+.1f}°, écart type {ecart.std():.1f}°")
""")
md(r"""
**Question 3 (interprétation).** Quand le bras ne bouge pas, quelle valeur prend l'accélération $x$ ? Retrouvez-la avec
la loi $a_x = -g\cos\theta$. Pourquoi l'angle calculé par la carte a-t-il un petit biais constant ?

*Votre réponse :*

**Question 4 (interprétation).** Pendant le geste AUTRE (torsion), l'angle bouge-t-il ? Quel axe du gyroscope réagit ?
La machine à états se déclenche-t-elle ?

*Votre réponse :*
""")
md(r"""
## Partie C — Avec ou sans physique ? L'étude (A) / (B) / (C)

> **Objectif pour le projet.** Répondre, mesures à l'appui, à la question du guide : *des indicateurs issus d'un modèle
> de mouvement généralisent-ils mieux à une personne inconnue que 24 statistiques brutes ?*

| Variante | Entrées | Décision |
|---|---|---|
| **(A) règles seules** | $A$, $T$ et l'agitation hors du plan | seuils $A_{min}$, $T_{min}$ réglés sur l'entraînement |
| **(B) IA seule** | les 24 statistiques du cahier (moyenne, écart type, min, max des 6 axes) | MLP 24 → 16 → 5 |
| **(C) IA + physique** | $A$, $T$, $r$, $e_{mj}$, montée finie ?, et 5 statistiques de l'angle | MLP 10 → 16 → 5 |

Protocole (fixé avant les expériences) : mêmes fenêtres pour tous, **une personne laissée de côté à tour de rôle**, même
réseau à 16 neurones cachés, 25 %, 50 % et 100 % des répétitions d'entraînement, 5 graines. Critère : rappel moyen des
5 classes. Deux sources de gestes : réels (REHAB24-6) et simulés par le jerk minimal (le piège : une simulation
construite avec la loi avantage le modèle qui utilise la loi).
""")
code(r"""
from IPython.display import Image, Markdown, display
display(Image(os.path.join(FIGURES, "1_courbe_apprentissage.png")))        # courbe d'apprentissage des trois variantes
bilan = open(os.path.join(RESULTATS, "bilan.md"), encoding="utf-8").read()
display(Markdown(bilan.split("## Modèle final")[0].split("\n", 2)[2]))      # les deux tableaux de l'étude comparative
""")
md(r"""
**Question 5 (interprétation).** Avec 25 % des données puis 100 %, de combien de points (C) dépasse-t-elle (B) sur les
gestes réels ? L'écart est-il plus grand que la dispersion entre graines (± écart type) ? L'hypothèse du guide
(« surtout avec peu de répétitions ») est-elle confirmée ?

*Votre réponse :*

**Question 6 (interprétation).** Sur quels gestes l'écart (C) − (B) est-il le plus grand : réels ou simulés par le jerk
minimal ? Pourquoi fallait-il s'y attendre (guide, section 6, « piège classique ») ?

*Votre réponse :*
""")
code(r"""
display(Image(os.path.join(FIGURES, "2_rappel_par_classe.png"))); display(Image(os.path.join(FIGURES, "4_robustesse.png")))
""")
md(r"""
**Question 7 (interprétation).** Les règles (A) reconnaissent bien CORRECTE et TROP_RAPIDE mais mal AUTRE : pourquoi
deux seuils sur $A$ et $T$ ne peuvent-ils pas rejeter un mouvement qui n'est pas l'exercice ?

*Votre réponse :*

**Question 8 (interprétation).** Quand le capteur est tourné de 90° autour du bras, ou posé sur le bras gauche, que
devient (B) ? Et (C) ? Reliez cette différence à ce que chaque variante reçoit en entrée.

*Votre réponse :*
""")
md(r"""
## Partie D — Le modèle sur la carte : int8, mémoire, temps de calcul

> **Objectif pour le projet.** Remplir la colonne « Mesuré » du tableau des budgets TinyML (cahier, section 5).

Le réseau est quantifié après entraînement : poids sur 8 bits, calcul en entiers. Le même code C (`movewise_core.h`)
est (1) compilé pour le PC et comparé à Python fenêtre par fenêtre, (2) compilé par `avr-gcc` pour l'ATmega328P et
exécuté dans le simulateur `simavr`, qui compte les cycles d'horloge : c'est une mesure du microcontrôleur, sans la carte.
""")
code(r"""
display(Markdown("## Modèle final" + bilan.split("## Modèle final")[1]))    # modèle final, robustesse, budgets, C = Python
modele = DEC.charger_modele()                              # les poids int8 relus par le simulateur
print("Seuils physiques réglés sur l'entraînement :", {k: round(v, 2) for k, v in modele["seuils"].items()})
print("Poids de la première couche du réseau (C), en entiers 8 bits :"); print(modele["C"]["W1"][:3])
""")
md(r"""
**Question 9 (interprétation).** Comparez (B) et (C) : Flash, RAM, temps d'inférence, nombre de paramètres. Les cibles
du cahier (Flash ≤ 80 %, RAM ≤ 75 %, inférence ≤ 20 ms) sont-elles tenues ? Que manque-t-il à ces mesures ?

*Votre réponse :*

**Question 10 (interprétation).** La justesse baisse-t-elle de plus de 2 points entre flottant et int8 (cible du cahier) ?

*Votre réponse :*
""")
md(r"""
## Partie E — Le robot en direct

> **Objectif pour le projet.** Faire tourner le scénario complet, montrer les cas limites et la sécurité, mesurer les retards.

La fenêtre montre : à gauche la **caméra de la tourelle** (le patient est plus grand s'il est proche, décalé si la
tourelle ne le vise pas) et la **vue de dessus** (champ de la caméra, cône de l'ultrason, distances limites) ; à droite
la **LED**, le **buzzer**, le verdict de chaque répétition, puis l'angle du bras (vrai, IMU, caméra) et les mesures brutes.

**Touches.** `1` correcte, `2` amplitude insuffisante, `3` trop rapide, `4` autre mouvement, `A` série de 10 gestes ;
`M` mode C → B → A ; `D` tourner le capteur (30°, 90°) ; `N` bruit × 3 ; `G` bras gauche ; `I` débrancher le capteur ;
`F` vision Edge ↔ Fog ; flèches (maintenues) : déplacer le patient ; `P` pause ; `ÉCHAP` : fin et bilan de séance.

**Règles de décision** (cahier) : CORRECTE → LED verte + bip, compteur + 1 ; AMPLITUDE_INSUFFISANTE ou TROP_RAPIDE → LED
orange ; REPOS / AUTRE → rien ; confiance < 0,5 → AUTRE. **Sécurité** : patient à moins de 1 m → tourelle arrêtée et
analyse suspendue ; patient hors champ → la tourelle revient au centre, le capteur continue seul ; plus de mesures
depuis 0,5 s → LED rouge, plus aucun verdict.

**Expériences en direct** (dans l'ordre) :
1. `1`, `2`, `3` : trois gestes ; lisez $A$, $T$, $r$, $e_{mj}$ et le retard affiché.
2. `4` plusieurs fois : les autres mouvements déclenchent-ils la LED ?
3. `M` (mode B, le cahier d'origine) puis `1` : combien de temps après la fin du geste la LED s'allume-t-elle ?
4. `M` `M` (retour au mode C), `D` deux fois (capteur tourné de 90°), `1` ; puis `M` (mode B) et `1` : qui résiste ?
5. Flèche vers le bas maintenue : approchez le patient à moins de 1 m, lancez `1`.
6. `I` : débranchez le capteur 2 s, rebranchez.
""")
code(r"""
if not SANS_ECRAN:                                         # session interactive : une fenêtre s'ouvre (ÉCHAP pour finir)
    journal, mesures, bilan_seance, sim = S.simulateur()
    print("\n".join(journal)); print(json.dumps(bilan_seance, indent=1, ensure_ascii=False))
""")
md(r"""
**Démonstration automatique** (125 s, utile en secours) : gestes normaux → le patient se décale (la tourelle suit) →
il s'approche trop (sécurité) → capteur tourné de 90° en mode C puis en mode B → panne du capteur.
""")
code(r"""
journal, mesures, bilan_seance, sim = S.simulateur(duree_max=S.DUREE_DEMO, scenario=S.scenario_demo(), questions=False,
                                                   sans_ecran=SANS_ECRAN, temps_reel=not SANS_ECRAN)   # la même chose, sans clavier
for ligne in journal:                                      # le journal complet de la séance
    print(ligne)
""")
code(r"""
# Analyse des mesures de la dernière séance
print(json.dumps(bilan_seance, indent=1, ensure_ascii=False))
lat, mode = np.array(mesures["latence_ms"], float), np.array(mesures["mode"])
fig, axs = plt.subplots(1, 2, figsize=(14, 3.6))
for m, couleur in (("C", VERT), ("B", ORANGE), ("A", BLEU)):
    choix = (mode == m) & np.isfinite(lat)
    if choix.any():
        axs[0].plot(np.array(mesures["t"])[choix], lat[choix], "o", color=couleur, ms=9, mec="white", label=f"mode {m}")
        print(f"mode {m} : {choix.sum()} verdicts, retard médian après la fin vraie du geste {np.median(lat[choix]):+.0f} ms")
axs[0].axhline(200, color=GRIS, ls="--"); axs[0].text(2, 230, "cible du cahier : 200 ms", color=GRIS)
axs[0].set_xlabel("temps (s)"); axs[0].set_ylabel("retard du verdict (ms)"); axs[0].legend(); axs[0].set_title("Retard entre la fin vraie du geste et la LED")
imu, cam = np.array(sim.angles["imu"]), np.array(sim.angles["camera"])     # Bland-Altman : angle IMU contre angle caméra
d = imu - cam; axs[1].scatter((imu + cam) / 2, d, s=6, color=BLEU, alpha=0.4)
for y in (d.mean(), d.mean() + 1.96 * d.std(), d.mean() - 1.96 * d.std()):
    axs[1].axhline(y, color=GRIS, ls="--")
axs[1].set_xlabel("moyenne des deux angles (°)"); axs[1].set_ylabel("IMU − caméra (°)")
axs[1].set_title(f"Accord IMU / caméra : biais {d.mean():+.1f}°, limites [{d.mean() - 1.96 * d.std():+.1f} ; {d.mean() + 1.96 * d.std():+.1f}]°")
plt.tight_layout(); plt.show()
""")
md(r"""
**Question 11 (interprétation, cahier O2).** En mode C puis en mode B, quel est le retard entre la fin vraie du geste
et la LED ? La cible de 200 ms est-elle tenue dans les deux modes ? D'où faut-il compter la latence pour que la cible ait
un sens (guide, section 8) ?

*Votre réponse :*

**Question 12 (interprétation).** Capteur tourné de 90° : que répond le mode C ? le mode B ? Retrouvez dans le journal
les deux lignes qui le montrent.

*Votre réponse :*

**Question 13 (sécurité).** Citez les trois situations où le robot cesse d'agir normalement, et ce qu'il fait dans
chacune. Que devrait-il faire de plus avec un vrai patient ?

*Votre réponse :*

## Bilan — Fiche Edge / Fog du projet

| Fonction | Où ? | Mesure qui justifie le choix |
|---|---|---|
| Angle du bras, machine à états, verdict (LED, buzzer) | **Edge : Arduino Uno** | retard quasi nul en mode C ; Flash 37 %, RAM 36 %, réseau 2,6 ms (ATmega328P simulé) |
| Pose (MediaPipe), suivi par la tourelle | **Edge : Raspberry Pi 4** | à mesurer sur le Pi (images par seconde, retard) ; hypothèse du simulateur : 110 ms |
| Bilan de séance, questions de bien-être | **Fog : PC local** | pas de contrainte de temps ; rien ne part dans le cloud |
| Reconnaissance de l'exercice par Qwen2-VL (votre notebook) | **Fog : PC avec GPU**, hors ligne | 2,2 milliards de paramètres : impossible sur l'Uno et sur le Pi |

**Question 14 (éthique).** Une caméra filme un patient chez lui. Quelles images quittent l'appareil ? Qui lit le bilan ?
Que répondez-vous à un patient qui refuse la caméra (le capteur seul suffit-il) ?

*Votre réponse :*
""")
nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
os.environ["MOVEWISE_SANS_ECRAN"] = "1"
os.chdir(racine)
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": racine}}).execute()
nbf.write(nb, os.path.join(racine, "MoveWise_simulation.ipynb"))
print("Notebook écrit et exécuté :", len(C), "cellules")
