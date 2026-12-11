# MoveWise Coach — robot de suivi des exercices de rééducation

Projet TinyMLOps · Robotique et IA · 4IA4 · Groupe G3 AetherX · ESPRIT
Encadrant : M. Bilel Charfi

## Objectif
Donner au patient qui fait sa rééducation à domicile un retour immédiat sur chaque répétition d'élévation latérale du bras, grâce à un modèle int8 embarqué sur Arduino Uno, et fournir au kinésithérapeute un bilan chiffré de chaque séance.

## Équipe
| Rôle | Membre |
|---|---|
| Chef de projet, simulation & tests | Nesrine Ghaddab |
| Données | Ons Touati |
| Modèle | Manel Dhaouadi |
| Embarqué | Molka Makri |
| MLOps | Hanine Gmati |

## Comment fonctionne le robot
Le robot a **deux niveaux d'IA** :

| Niveau | Matériel | IA | Rôle |
|---|---|---|---|
| 1. Embarqué (obligatoire) | MPU-6050 sur l'avant-bras + **Arduino Uno** | **MLP int8 24 → 16 → 5** (485 paramètres) | Classe chaque fenêtre de 2 s : CORRECTE, AMPLITUDE_INSUFFISANTE, TROP_RAPIDE, REPOS, AUTRE → LED verte + bip ou LED orange. Sans Internet. |
| 2. Vision (extension) | Caméra + **Raspberry Pi 4** / PC local | **MediaPipe Pose** + analyse de l'angle du bras | Compte les répétitions, mesure amplitude et tempo, prépare le bilan pour le kiné. |

![Architecture](docs/architecture_movewise.png)

## Simulation (Wokwi)
Lien : https://wokwi.com/projects/483055564933796865

Montage : Arduino Uno, MPU-6050 (I²C), LED verte (broche 9), LED orange (broche 10), buzzer (broche 8), bouton (broche 2).
Le code lit le capteur à 50 Hz et calcule les 24 caractéristiques au fil de l'eau (sans garder la fenêtre en RAM). Pour la S4, la décision est une règle à seuils ; elle sera remplacée par le MLP int8 en S5.

Scénarios testés :
| Réglage du capteur | Résultat |
|---|---|
| Bras au repos | REPOS, aucune LED |
| Bras levé à ~79°, 80 °/s | CORRECTE, LED verte + bip |
| Bras levé à ~29° | AMPLITUDE_INSUFFISANTE, LED orange |
| Rotation > 200 °/s | TROP_RAPIDE, LED orange |

Temps de décision mesuré : **0,43 ms**.

## Données
| Source | Type | Contenu |
|---|---|---|
| **REHAB24-6** (Zenodo, DOI 10.5281/zenodo.13305826) | Trouvées, réelles | 1 072 répétitions, 10 personnes, 6 exercices, dont **178 répétitions d'élévation latérale du bras** ; 568 correctes, 504 incorrectes ; 0 ligne en erreur |
| Données simulées du MPU-6050 | Simulées | 6 personnes virtuelles, 5 classes, 1 770 fenêtres de 2 s |

Les deux jeux sont **séparés par personne** : les personnes de test ne sont jamais vues à l'entraînement.

## Résultats S4
**Modèle embarqué (Arduino), données simulées, test sur 2 personnes jamais vues :**
| Modèle | Paramètres | Justesse |
|---|---|---|
| Arbre de décision (profondeur ≤ 6), référence | 31 nœuds | 85,9 % |
| MLP 24 → 32 → 16 → 5, candidat | 1 413 | 83,2 % |
| **MLP 24 → 16 → 5, retenu** | **485** | **89,8 %** (float) / **89,7 %** (int8, 548 octets) |

**Vision (Raspberry Pi / PC), données réelles REHAB24-6 :**
| Modèle | Résultat |
|---|---|
| Compteur de répétitions V2 (MediaPipe + CLIP) | 16 vidéos de test : erreur moyenne 2,6 répétitions par vidéo, F1 = 0,72 |
| Coach de séance (angle du bras) | Vidéo PM_016 : 10 répétitions détectées sur 10, dont 4 à revoir (amplitude insuffisante, trop rapide, trop lente) |

## Structure du dépôt
```
README.md
docs/                 cahier des charges, schéma, matrice de confusion, animation du robot
simulation/           sketch.ino + diagram.json (Wokwi)
model/                MoveWise_prototype_IA.ipynb (modèle embarqué, Kaggle / Colab)
data/                 enregistrements CSV (à venir)
travaux_plateforme/   notebooks vision : exploration REHAB24-6, comptage, coach de séance, Qwen2-VL
```

## Lancer le projet
**Simulation :** ouvrir le lien Wokwi, cliquer sur ▶, puis régler les curseurs du MPU-6050.

**Modèle embarqué :** ouvrir `model/MoveWise_prototype_IA.ipynb` dans Kaggle ou Colab, puis *Run All*. Sans CSV, le notebook utilise les données simulées.

## Prochaines étapes (S5)
- Entraîner le MLP sur des **données réelles** : angle et vitesse du bras tirés de REHAB24-6 (élévation latérale), puis enregistrements avec le MPU-6050.
- Exporter le MLP int8 en C et l'intégrer dans le code Arduino ; vérifier que la sortie C est égale à la sortie Python.
- Mesurer Flash, RAM et latence sur la carte.
- Compter les vraies répétitions (pics d'angle) au lieu des fenêtres de 2 s.

## Licence des données
REHAB24-6 : CC BY-NC 4.0, usage académique uniquement.
