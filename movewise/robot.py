"""Le robot simulé : tourelle pan-tilt (2 servomoteurs SG90), ultrason HC-SR04, caméra et pose du Raspberry Pi.

Géométrie (vue de dessus) : le robot est en (0, 0) et regarde vers +d. Le patient est à la distance d (m) devant lui
et décalé de x (m) sur le côté. La tourelle porte la caméra et l'ultrason.
"""
import math
import numpy as np
from . import physique as P
from .config import VITESSE_SERVO, CHAMP_CAMERA_DEG, DISTANCE_MIN, DISTANCE_MAX

HAUTEUR_CAMERA, HAUTEUR_POITRINE = 0.90, 1.25           # caméra posée sur une table ; point visé sur le patient (m)


class Tourelle:
    "Deux servomoteurs qui ne tournent pas instantanément : au plus 300 °/s (SG90 : 60° en 0,2 s)."

    def __init__(self):
        self.pan = self.tilt = 0.0                       # angles réels (degrés)
        self.consigne_pan = self.consigne_tilt = 0.0     # angles demandés par le Raspberry
        self.gelee = False                               # sécurité : servos arrêtés

    def commander(self, pan, tilt):
        self.consigne_pan = max(-80.0, min(80.0, pan)); self.consigne_tilt = max(-25.0, min(35.0, tilt))

    def pas(self, dt):
        if self.gelee:
            return
        limite = VITESSE_SERVO * dt
        self.pan += max(-limite, min(limite, self.consigne_pan - self.pan))
        self.tilt += max(-limite, min(limite, self.consigne_tilt - self.tilt))


class Ultrason:
    "HC-SR04 monté sur la tourelle : d = c t / 2. La carte suppose 20 °C sauf si la compensation est activée."
    DEMI_CONE = 15.0                                     # demi-angle du cône d'émission (degrés)
    MUR = 3.5                                            # distance du mur du fond (m)

    def __init__(self, rng, temperature_piece=28.0):
        self.rng, self.temperature, self.compense = rng, temperature_piece, False

    def mesurer(self, distance_patient, ecart_deg):
        "Distance mesurée (m) : le patient s'il est dans le cône, sinon le mur. None si l'écho se perd (hors 2 cm - 4 m)."
        vraie = distance_patient if abs(ecart_deg) <= self.DEMI_CONE else self.MUR
        echo = P.echo_ultrason(vraie, self.temperature, self.rng)
        return P.distance_ultrason(echo, self.temperature if self.compense else 20.0)


class Vision:
    """La pose calculée à partir de la caméra, avec son vrai défaut : elle arrive EN RETARD.
    Edge = sur le Raspberry Pi 4 (lent : peu d'images par seconde) ; Fog = sur le PC local (rapide, mais il faut le réseau).
    Les valeurs par défaut sont des ordres de grandeur (hypothèses) à remplacer par vos mesures sur le Raspberry."""
    LIEUX = {"edge": dict(periode=0.110, latence=0.110), "fog": dict(periode=0.040, latence=0.040 + 0.020)}

    def __init__(self, rng, lieu="edge"):
        self.rng, self.lieu = rng, lieu
        self.en_attente = []                             # résultats calculés, pas encore « arrivés »
        self.resultat = None; self.t_prochain = 0.0; self.t_dernier_vu = -10.0

    def pas(self, t, patient_x, patient_d, tourelle, theta, phi, theta_reel_camera=None):
        "Prend une image quand c'est le moment, et renvoie le dernier résultat arrivé (ou None)."
        r = self.LIEUX[self.lieu]
        if t >= self.t_prochain:
            self.t_prochain = t + r["periode"]
            cap = math.degrees(math.atan2(patient_x, patient_d)); distance = math.hypot(patient_x, patient_d)
            erreur_pan = cap - tourelle.pan
            erreur_tilt = math.degrees(math.atan2(HAUTEUR_POITRINE - HAUTEUR_CAMERA, distance)) - tourelle.tilt
            vu = abs(erreur_pan) < CHAMP_CAMERA_DEG / 2 - 4 and 0.5 < distance < 3.2
            # angle vu par une caméra 2D : la projection du bras dans le plan de l'image (exact seulement si le plan du
            # geste fait face à la caméra), plus le bruit de la pose (environ 2,5°)
            th, ph = math.radians(theta), math.radians(phi - erreur_pan)
            angle_2d = math.degrees(math.atan2(abs(math.sin(th) * math.cos(ph)), math.cos(th)))
            if theta_reel_camera is not None:
                angle_2d = theta_reel_camera
            self.en_attente.append((t + r["latence"], dict(t_image=t, vu=vu, erreur_pan=erreur_pan + self.rng.normal(0, 0.5),
                                                              erreur_tilt=erreur_tilt, theta_camera=angle_2d + self.rng.normal(0, 2.5 if theta_reel_camera is None else 0.0),
                                                              latence_ms=1000 * r["latence"])))
        nouveau = None
        while self.en_attente and self.en_attente[0][0] <= t:
            nouveau = self.en_attente.pop(0)[1]
        if nouveau:
            self.resultat = nouveau
            if nouveau["vu"]:
                self.t_dernier_vu = t
        return nouveau


def etat_securite(distance_mesuree, patient_vu):
    "Règles de sécurité du robot. Renvoie (état, texte)."
    if distance_mesuree is not None and distance_mesuree < DISTANCE_MIN:
        return "TROP_PRES", "TROP PRÈS : tourelle arrêtée, analyse suspendue — reculez"
    if not patient_vu:
        return "HORS_CHAMP", "Patient hors champ : recherche — capteur IMU seul"
    if distance_mesuree is None or distance_mesuree > DISTANCE_MAX:
        return "TROP_LOIN", "TROP LOIN : rapprochez-vous — capteur IMU seul"
    return "OK", "Distance correcte"
