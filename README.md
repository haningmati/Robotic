# MoveWise Coach — simulation temps réel et modèle embarqué

Projet TinyMLOps, groupe G3 AetherX (4IA4, ESPRIT). Ce dépôt contient la simulation temps réel du robot de suivi
des exercices de rééducation, le modèle int8 destiné à l'Arduino Uno, et l'étude « IA seule ou IA informée par la
physique » proposée par l'encadrant.

Tout tourne sur un PC, sans électronique. Les gestes du patient simulé sont de vraies abductions du bras tirées de
REHAB24-6 ; le capteur MPU-6050 est virtuel.

## Démarrer en trois commandes

```
pip install -r requirements.txt
python 5_simulateur.py --demo        # démonstration automatique de 125 s
python 5_simulateur.py               # session interactive au clavier
```

Test réel avec votre bras devant la webcam : `python 5_simulateur.py --webcam` (bras gauche : ajouter `--bras gauche` ;
voir « Ce qui n'a pas été testé »).
Le notebook `MoveWise_simulation.ipynb` reprend la forme du TP « Voir, entendre, décider » : cours, cellules à
exécuter, questions d'interprétation. La vidéo de secours de la démonstration est `resultats/demo_simulateur.mp4`.

## Ce que fait le système

```
MPU-6050 (avant-bras, 50 Hz)
   │  6 entiers 16 bits : ax ay az gx gy gz
   ▼
ARDUINO UNO ─ filtre complémentaire : gravité + gyroscope → angle du bras θ
            ─ machine à états repos / montée / descente (hystérésis) → A, T, r, e_mj
            ─ fenêtre de 2 s, recouvrement 50 %, statistiques calculées en flux
            ─ réseau int8 10 → 16 → 5 (261 paramètres) → CORRECTE, AMPLITUDE_INSUFFISANTE,
              TROP_RAPIDE, REPOS, AUTRE ; confiance < 0,5 → AUTRE
            ─ fin de répétition → LED verte + bip (compteur + 1) ou LED orange
   │  liaison série : une ligne par fenêtre, une ligne par répétition
   ▼
RASPBERRY PI 4 ─ caméra + pose → angle de référence, suivi du patient
               ─ consigne des 2 servomoteurs (tourelle pan-tilt), distance par HC-SR04
               ─ bilan de séance, 3 questions de bien-être (fichier local)
```

Sécurité simulée : patient à moins de 1 m → tourelle arrêtée, analyse suspendue ; patient hors champ → retour au
centre, capteur seul ; plus de mesures depuis 0,5 s → LED rouge, plus de verdict.

## Résultats mesurés

Tous les chiffres viennent de `resultats/bilan.md`, produit par les scripts. Les données sont des gestes réels vus
par un capteur virtuel : ce ne sont pas encore des mesures de votre MPU-6050.

| Cible du cahier des charges | Mesuré | Comment |
|---|---|---|
| O1 — justesse ≥ 85 % sur 2 personnes jamais vues | **90,0 %** par fenêtre en int8 (intervalle de Wilson 88,6 à 91,2) ; 95,6 % des répétitions bien jugées | `3_modele_final.py` |
| O2 — latence ≤ 200 ms | LED **16 ms avant à 64 ms après** la fin vraie du geste (médiane, 95e centile) avec la machine à états ; **1,9 s après** avec les fenêtres seules | test en flux |
| O3 — Flash ≤ 80 %, RAM ≤ 75 % | Flash **37,3 %**, RAM **36,1 %** (cœur embarqué seul) | avr-gcc, simavr |
| Temps d'inférence ≤ 20 ms | **2,6 ms** (réseau), 8,0 ms au pire pour un échantillon | simavr, 16 MHz |
| Fausses actions ≤ 2 par 10 min | **0,6** par 10 min (18 min sans exercice) | test en flux |
| Écart flottant → int8 ≤ 2 points | **0,1 point** | même jeu de test |
| Sortie C = sortie Python | même classe sur 99,85 % des 1 937 fenêtres ; mêmes classes sur l'ATmega328P simulé | `tests/test_c_python.py` |

### Avec ou sans physique

Rappel moyen des 5 classes, une personne laissée de côté à tour de rôle, 5 graines, gestes réels :

| Données d'entraînement | (A) règles seules | (B) IA seule, 24 statistiques | (C) IA + physique |
|---|---|---|---|
| 25 % | 65,7 % | 80,8 ± 0,7 % | 83,2 ± 1,2 % |
| 50 % | 65,4 % | 81,1 ± 1,2 % | 85,6 ± 0,7 % |
| 100 % | 65,6 % | 82,8 ± 1,0 % | 87,0 ± 0,4 % |

(C) dépasse (B) de 2,4 à 4,5 points, avec un réseau presque deux fois plus petit (261 paramètres contre 485).
L'hypothèse « surtout avec peu de données » n'est pas confirmée sur les gestes réels : l'écart y est le plus faible
à 25 %. Elle l'est sur les gestes simulés par le jerk minimal (4,7 points à 25 %, 3,2 à 100 %) : c'est le piège
signalé par le guide, une simulation construite avec la loi avantage le modèle qui utilise la loi.

Là où la physique change le plus le résultat, c'est la robustesse au montage (`figures/4_robustesse.png`) :

| Essai sur les 2 personnes de test | (B) | (C) |
|---|---|---|
| Capteur tourné de 90° autour du bras | 55,4 % | 89,4 % |
| Capteur posé sur le bras gauche | 75,4 % | 90,0 % |

Deux résultats négatifs, à dire tels quels :

- Les règles seules jugent très bien un vrai exercice (97,8 % des répétitions) mais prennent les autres mouvements
  pour des exercices : 24 fausses actions par 10 minutes.
- Le geste réel n'est pas un jerk minimal exact : sur 88 montées réelles, r vaut 2,29 en médiane au lieu de 1,875.
  Et l'étiquette « correct / incorrect » du kinésithérapeute de REHAB24-6 n'est pas prévisible à partir de A, T, r
  et e_mj (53 %, soit le hasard) : `1_donnees_reelles.py`.

## Les étapes, dans l'ordre

| Commande | Rôle | Durée |
|---|---|---|
| `python 1_donnees_reelles.py` | ce que contiennent les 88 répétitions réelles | 2 s |
| `python 2_etude_ABC.py` | étude (A) / (B) / (C), une personne de côté, 5 graines, 3 tailles | 5 min |
| `python 3_modele_final.py` | modèle final, int8, robustesse, test en flux, `model.h` | 40 s |
| `python tests/test_c_python.py` | le code C de la carte contre Python (il faut gcc) | 5 s |
| `python 4_budgets_avr.py` | Flash, RAM, temps sur ATmega328P simulé (il faut avr-gcc et simavr) | 20 s |
| `python 5_simulateur.py` | le simulateur temps réel | — |
| `python 6_figures.py` | figures et `resultats/bilan.md` | 15 s |

`sh tout_refaire.sh` enchaîne tout. Les résultats sont déjà fournis dans `resultats/` : le simulateur fonctionne
sans rien relancer. Sous Windows, les étapes avec gcc et avr-gcc demandent WSL ou MinGW ; elles sont facultatives.

## Le simulateur

Touches : `1` correcte, `2` amplitude insuffisante, `3` trop rapide, `4` autre mouvement, `A` série de 10 gestes,
`M` mode C → B → A, `D` tourner le capteur (30°, 90°), `N` bruit × 3, `G` bras gauche, `I` débrancher le capteur,
`F` vision Edge ↔ Fog, flèches maintenues pour déplacer le patient, `P` pause, `ÉCHAP` fin et bilan.

Les trois modes permettent de comparer en direct : C (machine à états + réseau physique, retenu), B (fenêtres
seules, le cahier d'origine), A (seuils seuls). À la fin, le bilan de séance est enregistré dans `seances/`.

L'Arduino simulé ne reçoit que les 6 entiers du capteur. Son temps de calcul est celui mesuré sur l'ATmega328P
simulé. La latence de la vision (110 ms en Edge, 60 ms en Fog) est une hypothèse à remplacer par vos mesures.

## Arborescence

```
movewise/            physique.py   lois : jerk minimal, capteur virtuel, ultrason
                     donnees.py    gestes réels, personnes, flux étiquetés
                     chaine.py     la chaîne embarquée en Python (= movewise_core.h)
                     modele.py     règles, MLP, quantification int8, Wilson, McNemar
                     etude.py      protocole (A) / (B) / (C)
                     decision.py   verdict en temps réel (modes A, B, C)
                     patient.py    patient virtuel, patient webcam (MediaPipe)
                     robot.py      tourelle, ultrason, vision Edge / Fog
                     simulateur.py simulation et affichage Pygame
arduino/movewise/    movewise.ino, movewise_core.h, model.h (généré)
arduino/banc_avr/    programme de mesure pour avr-gcc et simavr
tests/               C = Python, vérification de syntaxe du .ino
donnees/             rehab24_6_ex1_bras.npz (88 répétitions réelles)
resultats/ figures/  mesures, bilan.md, figures, vidéo de la démonstration
docs/                cahier des charges corrigé
figures/schema_*.png schéma d'architecture et schéma de câblage (outils/schemas.py)
CORRECTIONS.md       erreurs relevées dans le notebook, le modèle et le cahier des charges
```

## Ce qui n'a pas été testé

- **La webcam.** Le mode `--webcam` est écrit, la géométrie de la pose est vérifiée sur des points synthétiques, mais
  il n'a jamais tourné avec une vraie caméra (aucune caméra ni modèle MediaPipe sur la machine de développement).
  Premier lancement : le modèle de pose (5,8 Mo) est téléchargé. Dans ce mode, le capteur virtuel est déduit de la
  caméra, avec 0,35 s de retard : la comparaison IMU / caméra n'y est donc pas une vérification indépendante.
- **Le programme `movewise.ino`.** Seule sa syntaxe est vérifiée (avr-g++ avec de faux en-têtes Arduino). Le cœur
  `movewise_core.h` est compilé pour l'ATmega328P et mesuré. Wire, Servo, Serial, le câblage et `micros()` restent à
  mesurer sur votre carte.
- **Le fichier REHAB24-6 complet.** Zenodo n'était pas joignable depuis la machine de développement. Les données
  viennent des positions 2D segmentées (caméra 18) redistribuées dans le dépôt ExerciseLLM : 88 des 178 répétitions
  de l'exercice 1, 8 personnes sur 10.

## Limites

- Le capteur est virtuel. La comparaison finale doit être refaite avec les enregistrements MPU-6050 du groupe
  (protocole du cahier : 6 personnes, 3 séries, 5 classes). `movewise/etude.py` s'applique tel quel à ces mesures.
- Les classes « amplitude insuffisante » et « trop rapide » sont obtenues en réglant l'amplitude et la durée de
  gestes réels. REHAB24-6 ne contient ni ces étiquettes ni de mesures inertielles.
- La direction 3D du bras est reconstruite à partir d'une seule caméra en négligeant la perspective.
- Les seuils, le modèle de jerk minimal et la règle de verdict demandent l'avis d'un kinésithérapeute.
- Le choix « si le réseau répond REPOS à la fin d'un geste, appliquer les seuils » a été fait après avoir regardé
  les erreurs sur les 2 personnes de test : à confirmer sur de nouvelles personnes.
- Prototype de recherche : il ne remplace pas l'avis d'un soignant.

## Sources

- REHAB24-6 : Černek, Sedmidubský, Budíková, *REHAB24-6: Physical Therapy Dataset for Analyzing Pose Estimation
  Methods*, SISAP 2024. https://zenodo.org/records/13305826 — licence CC BY-NC 4.0 (usage non commercial, citer l'article).
- Positions 2D segmentées : https://github.com/jessicaxtang/ExerciseLLM (dataset/REHAB24-6).
- Jerk minimal : Flash et Hogan, J. Neuroscience 5(7), 1985. Mesures de fluidité : Hogan et Sternad, 2009.
- Guide « MoveWise Coach — IA informée » de l'encadrant (décembre 2026).
