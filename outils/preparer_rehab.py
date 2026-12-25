"""Prépare les données réelles : REHAB24-6, exercice 1 (abduction du bras droit) -> directions du bras.

Source   : REHAB24-6 (Černek, Sedmidubský, Budíková, SISAP 2024), https://zenodo.org/records/13305826, licence CC BY-NC 4.0.
Fichiers : positions 2D des 26 articulations (caméra 18, 30 images/s), une répétition par fichier .npy, telles que
           redistribuées dans le dépôt https://github.com/jessicaxtang/ExerciseLLM (dataset/REHAB24-6/2d_joints_segmented.zip).

Ce que fait le script (aucun apprentissage ici, seulement de la géométrie) :
  1. pour chaque répétition, il lit l'épaule, le coude et le poignet droits ;
  2. il transforme chaque segment (bras, avant-bras) en un vecteur unitaire 3D d = (avant, haut, côté) :
        - la composante verticale se lit directement dans l'image (l'axe vertical de l'image est la verticale) ;
        - la composante horizontale de l'image donne « vers l'avant » ;
        - la profondeur (« sur le côté ») est déduite de la longueur du segment : dz = sqrt(1 - dx² - dy²) ;
     hypothèse : projection orthographique (la perspective est négligée, voir LIMITES dans le README) ;
  3. il enregistre le tout dans donnees/rehab24_6_ex1_bras.npz (fichier léger, relu par movewise/donnees.py).

Usage : python outils/preparer_rehab.py chemin/vers/2d_joints_segmented
"""
import sys, os
import numpy as np
import pandas as pd

EPAULE_D, COUDE_D, POIGNET_D = 12, 13, 14          # RightArm, RightForeArm, RightHand dans joints_names.txt


def direction_segment(points, i, j):
    "Vecteur unitaire 3D (avant, haut, côté) du segment i -> j pour chaque image, à partir des pixels 2D."
    v = points[:, j] - points[:, i]                    # vecteur du segment en pixels (x vers la droite, y vers le bas)
    longueur = np.linalg.norm(v, axis=1)               # longueur projetée (pixels)
    k = max(3, len(points) // 12)                      # quelques images au début et à la fin : le bras pend, à la verticale
    l0 = np.median(np.r_[longueur[:k], longueur[-k:]]) # longueur réelle du segment à l'échelle de l'image
    dx, dy = v[:, 0] / l0, -v[:, 1] / l0               # composantes « avant » et « haut » (y image vers le bas -> signe moins)
    depasse = np.maximum(np.sqrt(dx**2 + dy**2), 1.0)  # un vecteur unitaire ne peut pas dépasser 1 (bruit, perspective)
    dx, dy = dx / depasse, dy / depasse
    dz = np.sqrt(np.clip(1 - dx**2 - dy**2, 0, 1))     # composante « sur le côté » (profondeur), toujours positive
    return np.c_[dx, dy, dz].astype(np.float32)


def main(racine):
    annotations = pd.read_csv(os.path.join(racine, "annotations.csv"))
    ex1 = annotations[annotations.exercise_id == 1].reset_index(drop=True)     # exercice 1 : abduction du bras
    sortie = {"personne": [], "correct": [], "video": [], "repetition": [], "debut": [], "longueur": []}
    avant_bras, bras, debut = [], [], 0
    for ligne in ex1.itertuples():
        points = np.load(os.path.join(racine, "Ex1-segmented", ligne.file_name))   # (images, 26 articulations, 2)
        avant_bras.append(direction_segment(points, COUDE_D, POIGNET_D))            # coude -> poignet : là où est le capteur
        bras.append(direction_segment(points, EPAULE_D, COUDE_D))                   # épaule -> coude
        sortie["personne"].append(int(ligne.person_id)); sortie["correct"].append(int(ligne.correctness))
        sortie["video"].append(ligne.video_id); sortie["repetition"].append(int(ligne.repetition_number))
        sortie["debut"].append(debut); sortie["longueur"].append(len(points)); debut += len(points)
    ici = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cible = os.path.join(ici, "donnees", "rehab24_6_ex1_bras.npz")
    np.savez_compressed(cible, avant_bras=np.concatenate(avant_bras), bras=np.concatenate(bras), fps=30,
                        **{k: np.array(v) for k, v in sortie.items()})
    print(f"{len(ex1)} répétitions réelles, {ex1.person_id.nunique()} personnes -> {cible}")
    print(ex1.groupby(["person_id", "correctness"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2d_joints_segmented")
