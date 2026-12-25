# Bilan chiffré (généré par 6_figures.py)

## Étude comparative — Gestes réels (REHAB24-6, 8 personnes)

6833 fenêtres de 2 s ; une personne laissée de côté à tour de rôle ; 5 graines (moyenne ± écart type entre graines).

| Données d'entraînement | (A) règles | (B) IA seule | (C) IA + physique | (C) − (B) |
|---|---|---|---|---|
| 25 % — rappel moyen | 65.7 ± 1.9 % | 80.8 ± 0.7 % | 83.2 ± 1.2 % | +2.4 points |
| 50 % — rappel moyen | 65.4 ± 0.3 % | 81.1 ± 1.2 % | 85.6 ± 0.7 % | +4.5 points |
| 100 % — rappel moyen | 65.6 ± 0.0 % | 82.8 ± 1.0 % | 87.0 ± 0.4 % | +4.3 points |
| 100 % — justesse | 71.4 ± 0.0 % | 83.3 ± 1.6 % | 85.5 ± 0.4 % | +2.2 points |

McNemar (B) contre (C), mêmes fenêtres (graine 0, 100 %) : (B) seule juste sur 483 fenêtres, (C) seule juste sur 693, p = 9.9e-10. Les fenêtres se recouvrent de 50 % : elles ne sont pas indépendantes, ce p est donc trop optimiste.

Verdict par répétition (vote des fenêtres d'une même répétition, graine 0) : (A) règles seules 84.5 % ; (B) IA seule 85.4 % ; (C) IA + physique 91.1 % (n = 911 gestes).

## Étude comparative — Gestes simulés par le jerk minimal (6 personnes)

5146 fenêtres de 2 s ; une personne laissée de côté à tour de rôle ; 5 graines (moyenne ± écart type entre graines).

| Données d'entraînement | (A) règles | (B) IA seule | (C) IA + physique | (C) − (B) |
|---|---|---|---|---|
| 25 % — rappel moyen | 80.8 ± 0.4 % | 85.1 ± 0.2 % | 89.8 ± 0.4 % | +4.7 points |
| 50 % — rappel moyen | 81.5 ± 0.4 % | 87.3 ± 1.1 % | 91.2 ± 0.3 % | +3.9 points |
| 100 % — rappel moyen | 82.0 ± 0.0 % | 89.1 ± 0.6 % | 92.3 ± 0.2 % | +3.2 points |
| 100 % — justesse | 80.4 ± 0.0 % | 88.0 ± 0.9 % | 90.5 ± 0.3 % | +2.5 points |

McNemar (B) contre (C), mêmes fenêtres (graine 0, 100 %) : (B) seule juste sur 206 fenêtres, (C) seule juste sur 308, p = 7.9e-06. Les fenêtres se recouvrent de 50 % : elles ne sont pas indépendantes, ce p est donc trop optimiste.

Verdict par répétition (vote des fenêtres d'une même répétition, graine 0) : (A) règles seules 99.1 % ; (B) IA seule 95.2 % ; (C) IA + physique 97.4 % (n = 720 gestes).

## Modèle final — 2 personnes réservées au test (jamais vues), gestes réels

| Mesure | (A) règles | (B) IA seule | (C) IA + physique |
|---|---|---|---|
| Justesse par fenêtre, flottant | 75.6 % | 86.7 % | 90.0 % |
| Justesse par fenêtre, **int8** | — | 86.0 % [84.4 ; 87.5] | 90.0 % [88.6 ; 91.2] |
| Écart flottant → int8 | — | +0.7 point | +0.1 point |
| Verdict juste par répétition, en flux | 97.8 % | 82.8 % | 95.6 % |
| Retard médian du verdict après la fin vraie du geste (p95) | -18 ms (+62) | +1887 ms (+2647) | -16 ms (+64) |
| Répétitions correctes comptées / vraies | 69 / 60 | 59 / 60 | 60 / 60 |
| Fausses actions sans exercice (par 10 min) | 24.0 | 0.6 | 0.6 |
| Paramètres du réseau | — | 485 | 261 |

Intervalle entre crochets : Wilson à 95 % sur 1937 fenêtres (optimiste, car les fenêtres se recouvrent).

Références du cahier : arbre de décision (profondeur 6, 75 nœuds) 78.8 % ; MLP 24 → 32 → 16 → 5 (1413 paramètres) 88.6 %.

### Robustesse (justesse par fenêtre, int8, 2 personnes de test)

| Essai | (A) | (B) | (C) |
|---|---|---|---|
| nominal | 75.6 % | 86.0 % | 90.0 % |
| capteur tourné de 30° | 75.6 % | 85.3 % | 89.7 % |
| capteur tourné de 90° | 75.4 % | 55.4 % | 89.4 % |
| capteur décalé de 6 cm | 75.7 % | 86.5 % | 90.2 % |
| carte inclinée de 10° | 75.4 % | 83.9 % | 89.3 % |
| bruit du capteur x 3 | 75.8 % | 86.9 % | 89.8 % |
| bras gauche (même montage) | 75.6 % | 75.4 % | 90.0 % |

### Accord angle IMU / angle vrai (Bland-Altman)

- personne 8 : biais +1.5°, limites d'accord [-2.4° ; +5.3°]
- personne 9 : biais -3.1°, limites d'accord [-7.6° ; +1.3°]

## Budgets TinyML — ATmega328P (Arduino Uno), cœur embarqué compilé par avr-gcc et exécuté dans simavr

| Grandeur | Cible du cahier | (B) IA seule | (C) IA + physique | Outil |
|---|---|---|---|---|
| Flash (cœur embarqué) | ≤ 25,6 Ko (80 %) | 12788 o (39.6 %) | 12034 o (37.3 %) | avr-size |
| RAM (globales + pile mesurée) | ≤ 1 536 o (75 %) | 431 + 317 = 748 o (36.5 %) | 431 + 309 = 740 o (36.1 %) | avr-size + pile peinte |
| Temps d'inférence (réseau int8) | ≤ 20 ms | 4.3 ms | 2.6 ms | simavr, minuterie 1 |
| Descripteurs d'une fenêtre | — | 1.23 ms | 0.43 ms | simavr |
| Un échantillon (filtre + machine à états) | < 20 ms (période) | 1.18 ms en moyenne, 8.0 ms au pire | 1.18 ms en moyenne, 8.0 ms au pire | simavr |
| Mêmes classes que Python sur l'AVR simulé | oui | oui | oui | 4_budgets_avr.py |

Ces mesures portent sur le cœur embarqué seul (filtre, machine à états, descripteurs, réseau). Le noyau Arduino, Wire (I2C), Servo et Serial s'y ajoutent sur la vraie carte : à mesurer avec l'IDE Arduino (hypothèse : + 5 à 7 Ko de Flash, + 350 à 450 o de RAM).

## Vérification C = Python (code de la carte compilé pour PC)

1937 fenêtres de 30 flux : même classe dans 100.00 % des cas pour (B) et 99.85 % pour (C) ; 230 fins de répétition sur 230 détectées au même échantillon ; écart maximal sur l'angle 0.0001°.
