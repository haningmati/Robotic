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

## Structure du dépôt
```
docs/          cahier des charges, schéma d'architecture
data/          enregistrements CSV (téléphone, puis MPU-6050)
model/         notebook Colab du prototype d'IA
simulation/    simulation Wokwi (sketch.ino + diagram.json)
firmware/      code Arduino final (à venir)
```

## Lancer la simulation (Wokwi)
1. Aller sur https://wokwi.com et créer un projet **Arduino Uno**.
2. Remplacer le contenu de `diagram.json` et de `sketch.ino` par ceux du dossier `simulation/`.
3. Cliquer sur ▶, appuyer sur le bouton bleu, puis régler les curseurs du MPU-6050.

Lien du projet Wokwi : https://wokwi.com/projects/483055564933796865

## Lancer le prototype d'IA (Colab)
1. Ouvrir `model/MoveWise_prototype_IA.ipynb` dans Google Colab.
2. Déposer les CSV dans un dossier `data/` (sinon des données simulées sont utilisées).
3. *Exécution → Tout exécuter*.

Dépendances : numpy, pandas, scikit-learn, matplotlib (déjà présentes dans Colab).

## Avancement
- **S4** : cahier des charges, simulation Wokwi (règle à seuils), prototype d'IA (baseline + MLP, quantification int8).
- **S5** : modèle int8 exporté en C sur l'Uno, vérification C = Python.
