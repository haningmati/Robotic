# Corrections — notebook, modèle et cahier des charges

Ce document liste les erreurs relevées dans `final_draft_.ipynb`, dans `best_multimodal_model_v2.pth` et dans le
cahier des charges, avec la correction apportée dans ce dépôt. Les chiffres cités viennent des sorties enregistrées
dans votre notebook et de `resultats/bilan.md`.

## L'essentiel

1. Le notebook et le fichier `.pth` ne sont pas le modèle du cahier des charges. Le cahier annonce un réseau int8 de
   485 paramètres sur un Arduino Uno, alimenté par un MPU-6050. Le notebook ajuste Qwen2-VL (2,2 milliards de
   paramètres, GPU T4) sur des vidéos. Aucun des deux fichiers fournis ne peut tourner sur la carte.
2. Le notebook reconnaît bien **quel** exercice est fait (95,4 % sur les clips de test) mais ne sait pas dire s'il est
   **bien** fait : 58,5 % pour une tâche à deux classes, soit à peine mieux que le hasard.
3. Le cahier des charges contient quatre points qui empêcheraient la démonstration de tenir ses cibles : TensorFlow
   Lite sur l'Uno, la latence de 200 ms avec des fenêtres de 2 s, le compteur de répétitions par fenêtre, et la plage
   du gyroscope.
4. Ce dépôt fournit le modèle du cahier, corrigé sur ces quatre points et mesuré (voir `README.md`).

## 1. Le notebook `final_draft_.ipynb`

| # | Constat | Preuve dans le notebook | Correction |
|---|---|---|---|
| 1 | **Hors cahier des charges.** Vision + Qwen2-VL au lieu de MPU-6050 + MLP int8. | Cellule 17 : « all params: 2,211,164,672 » ; cellule 3 : `assert torch.cuda.is_available()`. | Le modèle embarqué est refait ici (`3_modele_final.py`). Qwen2-VL peut rester une option sur le PC local, hors ligne, pour reconnaître l'exercice. L'écart avec le cahier est à assumer et à expliquer en soutenance. |
| 2 | **La justesse « correct / incorrect » est au niveau du hasard.** | Cellule 27 : validation 53,5 %, test 58,5 % par clip, 62,3 % par répétition. Le modèle répond « correct » 367 fois sur 480 en validation. | Ne pas présenter ce modèle comme un juge de la qualité du geste. Sur les mêmes données, nos indicateurs physiques font 53 % et, avec le plan du geste, 61 % (`1_donnees_reelles.py`) : dans REHAB24-6, les fautes changent d'une personne à l'autre. |
| 3 | **Le contrôle de qualité laisse passer ce résultat.** `quality_status` ne vaut `REVIEW_REQUIRED` que si le modèle prédit une seule classe. | Cellule 33 : « Quality status: CANDIDATE_FOR_LOCAL_TESTING » avec 53,5 %. | Comparer la justesse à celle de la classe majoritaire (53,8 % en validation) et exiger une marge. |
| 4 | **L'entraînement réel ne correspond pas à la configuration enregistrée.** | Cellule 3 : `EPOCHS = 3`, `MAX_TRAIN_SAMPLES = None`. Cellule 23 : 512 clips sur 1 404, 2 époques, validation sur 80 clips sur 480. Le fichier exporté écrit `epochs_requested: 3` et `max_train_samples: None`. | Enregistrer les valeurs réellement utilisées (`FAST_*`). |
| 5 | **Le texte contredit le code.** | Cellule 34 : « Uses all participant-disjoint training repetitions and the full validation split ». Cellule 22 : « two epochs » et « small training subset ». | Corriger la cellule 34. |
| 6 | **Le meilleur modèle est choisi sur une perte dominée par le nom de l'exercice.** La perte porte sur toute la réponse JSON ; l'exercice est facile, la qualité difficile. | Perte de validation 0,052 alors que la qualité est au hasard. | Suivre séparément la justesse de la qualité en validation, et choisir le modèle sur elle. |
| 7 | **L'invite d'inférence n'est pas celle de l'entraînement.** | Cellule 36 : phrases ajoutées (« Pose detection coverage », « exercise: Unknown ») absentes de la cellule 13. | Utiliser la même invite, ou réentraîner avec la nouvelle. |
| 8 | **Les fenêtres d'inférence ne sont pas des répétitions.** Entraînement sur des répétitions découpées par l'annotation ; inférence sur des fenêtres fixes de 4 s. | Cellules 40 et 42. | Découper d'abord les répétitions. C'est le rôle de la machine à états de ce dépôt. |
| 9 | **Le conseil généré contredit le verdict.** | Cellule 29 : geste prédit « correct », conseil « The left elbow angle is too high, which may cause strain on the shoulder ». | Ne pas afficher de conseil rédigé par le modèle à un patient ; s'en tenir à des messages fixes validés. |
| 10 | **Le rejet « pas d'exercice » n'a jamais été validé.** Le seuil est le 1er centile du mouvement des clips d'entraînement : il rejette donc 1 % des vrais exercices par construction, et aucun contre-exemple n'a été testé. | Cellule 11. | Ici, la classe AUTRE est apprise sur 7 types de mouvements et mesurée : 0,6 fausse action par 10 minutes. |
| 11 | **Un seul découpage, 2 personnes de test.** | Cellule 9 : test = personnes 8 et 10. | Une personne laissée de côté à tour de rôle, 5 graines (`2_etude_ABC.py`). |
| 12 | **Pas de temps réel.** Une prédiction toutes les 5 s, l'aperçu se fige pendant le calcul. | Cellule 41 : « Inference may pause the preview ». | Verdict rendu à la fin du geste, calcul de 4 ms sur la carte simulée. |
| 13 | **Numéros de version incohérents.** | Titre « V3 », dossier `MoveWise_V2_Deployment`, `bundle_version: movewise-v3-coaching`. | Un seul numéro, affiché au démarrage (ici l'empreinte du modèle dans `model.h`). |

Deux points vérifiés et corrects : le découpage ne mélange aucune personne entre entraînement, validation et test
(cellule 9), et la normalisation du squelette par la longueur du tronc est juste.

## 2. Le fichier `best_multimodal_model_v2.pth`

Le fichier a été ouvert sans exécuter son contenu. Il contient :

- `architecture: QualityAwareMultimodalCounter`, `clip_name: openai/clip-vit-base-patch32`, `fps_target: 10` ;
- 1 287 779 paramètres : projections de 512 valeurs d'image et de 512 valeurs de texte (CLIP), de 132 valeurs de pose
  (33 points × 4), une porte de qualité 4 → 16 → 1, 4 convolutions temporelles, deux sorties par image (`end_head`,
  `active_head`).

| Constat | Conséquence |
|---|---|
| C'est un **compteur de répétitions** (fin de répétition, activité), pas un classifieur des 5 classes. | Il ne répond pas à l'objectif O1. |
| Il n'est produit par **aucune cellule** du notebook, qui enregistre un adaptateur LoRA. | Non reproductible : la classe Python et le script d'entraînement manquent du dépôt. |
| Il a besoin de CLIP ViT-B/32 en amont (environ 150 millions de paramètres). | Impossible sur l'Uno ; lourd pour le Raspberry Pi. |
| 5,2 Mo en flottant. | 160 fois la mémoire Flash de l'Uno (32 Ko). |
| 640 pas d'entraînement seulement (`num_batches_tracked`). | Aucune mesure de performance n'accompagne le fichier. |

Sans la définition de la classe, ce modèle ne peut pas être exécuté ici. S'il doit rester dans le projet, sa place est
sur le PC local, et il faut ajouter son code et une mesure.

## 3. Le cahier des charges

| # | Point | Problème | Correction, avec la mesure |
|---|---|---|---|
| 1 | « Quantification int8 (TensorFlow Lite) » sur l'Uno | TensorFlow Lite Micro ne vise pas l'ATmega328P (8 bits, 2 Ko de RAM). | Poids exportés dans `model.h`, inférence en entiers écrite à la main (`movewise_core.h`) : 2,6 ms, mêmes classes que Python. L'entraînement peut rester en Keras. |
| 2 | Latence ≤ 200 ms avec des fenêtres de 2 s | Le départ de la latence n'est pas défini. Avec une décision par seconde, la LED s'allume 1,9 s (médiane) après la fin vraie du geste. | Écrire : « de la fin du geste à la LED ». Avec la machine à états : 16 ms avant à 64 ms après la fin vraie du geste. |
| 3 | « CORRECTE → LED verte + bip (compteur + 1) » à chaque fenêtre | Une répétition couvre 3 à 5 fenêtres : le compteur compterait plusieurs fois le même geste. | Un verdict par répétition, à la fin du geste : 60 répétitions correctes comptées pour 60 vraies. |
| 4 | Plage du MPU-6050 non précisée | Une montée de 80° en 0,6 s atteint 1,875 × 80 / 0,6 = 250 °/s, la pleine échelle par défaut : saturation sur TROP_RAPIDE. | ± 500 °/s et ± 4 g (registres 0x1B et 0x1C à 0x08). |
| 5 | Fenêtre brute en RAM | 100 × 6 × 2 = 1 200 octets, soit 59 % de la RAM avant tout le reste. | Statistiques en flux sur deux blocs d'une seconde : 740 octets au total, pile comprise (36 %). |
| 6 | Les 24 statistiques dépendent de l'orientation du capteur | Capteur tourné de 90° : 55 %. Bras gauche : 75 %. Le cahier cite ce risque sans parade mesurée. | Indicateurs physiques (angle, A, T, r, e_mj) : 89 % et 90 % dans les mêmes essais. |
| 7 | « 6 personnes × 3 séries × 5 classes ≈ 900 fenêtres » | Ce produit donne 900 répétitions, pas 900 fenêtres. Le groupe compte 5 noms (Nesrine Ghaddab deux fois) pour « 6 membres ». | Corriger le compte ; prévoir une sixième personne ou annoncer 5. |
| 8 | Source des données | REHAB24-6 n'a ni mesures inertielles ni étiquettes « amplitude » ou « vitesse ». | Le dire dans le cahier : gestes réels + capteur virtuel pour la simulation, enregistrements du groupe pour la mesure finale. |
| 9 | Classe AUTRE | Le cahier ne dit pas quels mouvements la composent. | 7 mouvements simulés (bras levé vers l'avant, main à la tête, balancement, torsion, attraper, secousse, demi-geste) : à compléter par vos enregistrements. |
| 10 | Colonnes vides | « Mesuré », lien Git, parts de contribution, planning réalisé. | La colonne « Mesuré » se remplit avec `resultats/bilan.md`. |
| 11 | Noms des classes | « REPETITION_CORRECTE » en section 2, « CORRECTE » ensuite. | Un seul nom : CORRECTE. |
| 12 | Ultrason et servomoteurs avec l'échantillonnage à 50 Hz | `pulseIn` bloque jusqu'à 23 ms pour 4 m : un échantillon serait manqué. | Attente limitée à 14 ms (2,4 m), mesure hors des fins de fenêtre. À vérifier sur la carte avec `micros()`. |

### Tableau « Modèles » du cahier, complété

| Modèle | Paramètres | Justesse sur les 2 personnes de test |
|---|---|---|
| Arbre de décision, profondeur 6 (75 nœuds) | — | 78,8 % |
| MLP 24 → 32 → 16 → 5 (candidat) | 1 413 | 88,6 % |
| MLP 24 → 16 → 5, int8 (prévu par le cahier) | 485 | 86,0 % |
| MLP 10 → 16 → 5, int8, entrées physiques (retenu) | 261 | 90,0 % |

Le réseau plus large gagne environ 2 points sur celui du cahier (88,6 % contre 86,7 % en flottant) : « agrandir le
réseau n'apporte rien » n'est pas tout à fait vrai. Changer les entrées apporte davantage, avec cinq fois moins de
paramètres.

## 4. Ce que couvre ce dépôt dans la fiche d'évaluation

| Critère | Preuve à montrer |
|---|---|
| S4 B6 — outil de simulation justifié | Pygame, comme le TP ; relié au cahier par la chaîne à 50 Hz et les règles LED / buzzer. |
| S4 B7 — premier scénario simulé | `python 5_simulateur.py --demo` |
| S4 B8 — prototype du modèle, première mesure | `resultats/bilan.md`, `figures/1_courbe_apprentissage.png` |
| S5 B4 — scénario complet, cas limites, sécurité | Démonstration : patient décalé, trop près, capteur tourné, capteur débranché. |
| S5 B5 — modèle intégré et mesuré | Le réseau int8 tourne dans la chaîne simulée ; justesse, retard, Flash, RAM, temps. |
| S5 B6 — résultats comparés aux critères | Tableau « Cible / Mesuré » du README, limites listées. |
| S5 C8, C9 — code documenté, reproductible | README, `requirements.txt`, `tout_refaire.sh`, schéma de la chaîne. |

Il reste à faire par le groupe : le schéma de câblage, les enregistrements réels du MPU-6050, la mesure sur la carte,
la pose sur le Raspberry Pi, et l'avis d'un kinésithérapeute sur les seuils.
