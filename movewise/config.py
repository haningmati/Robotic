"""Constantes du projet MoveWise Coach (reprises du cahier des charges, modifiables ici seulement)."""
import os

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # dossier du projet
DONNEES = os.path.join(RACINE, "donnees")
RESULTATS = os.path.join(RACINE, "resultats")
FIGURES = os.path.join(RACINE, "figures")
ARDUINO = os.path.join(RACINE, "arduino", "movewise")

# --- Capteur et fenêtres (cahier des charges, section 4) ---------------------------------------------------
FE = 50                      # fréquence d'échantillonnage du MPU-6050 (Hz)
DT = 1.0 / FE                # période (s) : 20 ms
FENETRE = 100                # fenêtre de 2 s = 100 échantillons
PAS = 50                     # recouvrement de 50 % : une décision par seconde
G = 9.81                     # pesanteur (m/s²)

# Réglage du MPU-6050 : ±4 g et ±500 °/s.
# Pourquoi pas ±2 g / ±250 °/s (valeurs par défaut) ? Une montée de 80° en 0,6 s a une vitesse maximale de
# 1,875 x 80 / 0,6 = 250 °/s : pile la pleine échelle par défaut, donc le gyroscope saturerait sur TROP_RAPIDE.
ACC_LSB_PAR_G = 8192.0       # AFS_SEL = 1 (±4 g)
GYR_LSB_PAR_DPS = 65.5       # FS_SEL = 1 (±500 °/s)

# --- Les 5 classes du cahier des charges --------------------------------------------------------------------
CLASSES = ["CORRECTE", "AMPLITUDE_INSUFFISANTE", "TROP_RAPIDE", "REPOS", "AUTRE"]
CORRECTE, AMPLITUDE, RAPIDE, REPOS, AUTRE = range(5)
COULEURS = {"CORRECTE": (40, 160, 70), "AMPLITUDE_INSUFFISANTE": (230, 130, 0), "TROP_RAPIDE": (200, 60, 160),
            "REPOS": (130, 130, 130), "AUTRE": (60, 110, 200)}
SEUIL_CONFIANCE = 0.50       # confiance < seuil -> AUTRE (règle du cahier)

# --- Chaîne physique (guide « IA informée ») ----------------------------------------------------------------
TAU_FILTRE = 0.5             # constante de temps du filtre complémentaire (s)
SEUIL_DEPART_DEG = 12.0      # hystérésis : le geste commence quand l'angle dépasse le repos de 12°
SEUIL_RETOUR_DEG = 7.0       # ... et se termine quand il revient à moins de 7° du repos
SEUIL_PIC_DEG = 6.0          # la montée est finie quand l'angle est redescendu de 6° sous son maximum
N_TAMPON = 48                # points de la montée gardés en mémoire (1 octet chacun) pour l'écart au geste lisse

# --- Robot (Raspberry Pi + tourelle + ultrason) --------------------------------------------------------------
DISTANCE_CIBLE = 1.5         # distance patient - caméra visée (m), cahier section 3
DISTANCE_MIN, DISTANCE_MAX = 1.0, 2.2   # hors de cette plage, l'analyse est suspendue (comportement de sécurité)
VITESSE_SERVO = 300.0        # SG90 : environ 60° en 0,2 s à vide, soit 300 °/s
CHAMP_CAMERA_DEG = 62.0      # champ horizontal de la caméra du Raspberry (module v2)
