"""Physique du projet : geste lisse (jerk minimal), géométrie du bras et capteur MPU-6050 virtuel.

Repère du monde : X vers l'avant du patient, Y vers le haut, Z sur le côté (côté du bras qui travaille).
Direction d'un segment : vecteur unitaire d = (sin(theta) sin(phi), -cos(theta), sin(theta) cos(phi))
    theta = élévation mesurée depuis la verticale (0 = bras pendant, 90° = bras à l'horizontale) ;
    phi   = azimut du plan du geste (0 = abduction pure sur le côté, 90° = bras levé vers l'avant).
"""
import numpy as np
from .config import G, FE, ACC_LSB_PAR_G, GYR_LSB_PAR_DPS

FE_INTERNE = 200                 # le mouvement est calculé à 200 Hz puis filtré et ramené à 50 Hz, comme le fait le capteur
G_MONDE = np.array([0.0, -G, 0.0])   # la pesanteur pointe vers le bas


# ---------------------------------------------------------------------------------------------------------------
# 1. Le modèle de mouvement lisse : jerk minimal (Flash et Hogan, 1985)
# ---------------------------------------------------------------------------------------------------------------
def jerk_minimal(s):
    "Forme d'un geste lisse entre 0 et 1 : 10 s^3 - 15 s^4 + 6 s^5, avec s = t / T entre 0 et 1."
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def vitesse_jerk_minimal(s):
    "Dérivée de la forme par rapport à s : son maximum vaut 1,875 en s = 0,5."
    s = np.clip(s, 0.0, 1.0)
    return 30 * s**2 - 60 * s**3 + 30 * s**4


# Fractions du temps auxquelles un geste lisse atteint 10 % et 90 % de son amplitude (résolues une fois pour toutes)
_s = np.linspace(0, 1, 20001)
S10 = float(_s[np.searchsorted(jerk_minimal(_s), 0.10)])      # 0,2476
S90 = float(_s[np.searchsorted(jerk_minimal(_s), 0.90)])      # 0,7524
PART_10_90 = S90 - S10                                        # 0,5048 : la montée de 10 % à 90 % dure la moitié du geste


def indicateurs_montee(t, theta, theta_repos):
    """Indicateurs physiques d'une montée, calculés sur les points (t, theta) enregistrés pendant la montée.

    Renvoie A (amplitude, degrés), T (durée équivalente d'un geste lisse, s), r (vitesse max x T / A, vaut 1,875 pour un
    geste lisse) et e_mj (écart quadratique au geste lisse de même amplitude et de même durée, sans dimension).
    La durée est mesurée entre 10 % et 90 % de l'amplitude : ces deux instants sont nets, alors que le début et la fin
    d'un geste lisse sont très progressifs (à 30 % du temps, un geste lisse n'a parcouru que 16 % de l'amplitude)."""
    t, theta = np.asarray(t, float), np.asarray(theta, float)
    a = float(theta.max() - theta_repos)                         # amplitude
    if a <= 1e-6 or len(t) < 4:
        return a, 0.0, 0.0, 0.0
    u = (theta - theta_repos) / a                                # montée normalisée entre 0 et 1
    i_max = int(np.argmax(u))
    i10 = int(np.argmax(u >= 0.10)); i90 = int(np.argmax(u >= 0.90))
    if i90 <= i10:
        return a, 0.0, 0.0, 0.0

    def instant(i, niveau):                                      # instant exact du passage (interpolation linéaire)
        if i == 0 or u[i] == u[i - 1]:
            return t[i]
        return t[i - 1] + (niveau - u[i - 1]) / (u[i] - u[i - 1]) * (t[i] - t[i - 1])

    t10, t90 = instant(i10, 0.10), instant(i90, 0.90)
    duree = (t90 - t10) / PART_10_90                             # durée équivalente T
    t0 = t10 - S10 * duree                                       # début du geste lisse aligné sur les mêmes passages
    vitesse = np.gradient(u, t)                                  # vitesse normalisée (1/s)
    r = float(vitesse[: i_max + 1].max() * duree)                # rapport sans dimension (1,875 si le geste est lisse)
    zone = (t >= t0) & (t <= t0 + duree) & (np.arange(len(t)) <= i_max)
    if zone.sum() < 3:
        return a, float(duree), r, 0.0
    e_mj = float(np.sqrt(np.mean((u[zone] - jerk_minimal((t[zone] - t0) / duree)) ** 2)))
    return a, float(duree), r, e_mj


# ---------------------------------------------------------------------------------------------------------------
# 2. Géométrie : angles <-> direction du segment
# ---------------------------------------------------------------------------------------------------------------
def direction(theta, phi):
    "Vecteur unitaire du segment pour une élévation theta et un azimut phi (radians). Tableaux acceptés."
    theta, phi = np.asarray(theta, float), np.asarray(phi, float)
    return np.stack([np.sin(theta) * np.sin(phi), -np.cos(theta), np.sin(theta) * np.cos(phi)], axis=-1)


def angles(d):
    "Élévation theta et azimut phi (radians) d'un vecteur unitaire d."
    d = np.asarray(d, float)
    return np.arccos(np.clip(-d[..., 1], -1, 1)), np.arctan2(d[..., 0], d[..., 2])


def _derivee(x, fe):
    "Dérivée temporelle par différences centrées."
    return np.gradient(x, 1.0 / fe, axis=0)


# ---------------------------------------------------------------------------------------------------------------
# 3. Le capteur virtuel : ce que mesurerait un MPU-6050 fixé sur l'avant-bras
# ---------------------------------------------------------------------------------------------------------------
def montage_par_defaut():
    "Paramètres du montage du capteur et de ses défauts (valeurs nominales : capteur parfait et bien posé)."
    return dict(longueur_bras=0.30,       # épaule -> coude (m)
                position_capteur=0.15,    # coude -> capteur, le long de l'avant-bras (m)
                rotation_montage=0.0,     # capteur tourné autour de l'avant-bras (rad)
                inclinaison=(0.0, 0.0),   # petit défaut d'alignement de la carte (rad)
                biais_acc=(0.0, 0.0, 0.0),   # biais de l'accéléromètre (m/s²)
                biais_gyr=(0.0, 0.0, 0.0),   # biais du gyroscope (rad/s)
                gain_acc=1.0, gain_gyr=1.0,  # erreurs d'échelle
                bruit_acc=0.05,           # bruit blanc de l'accéléromètre à 50 Hz (m/s²)
                bruit_gyr=0.004,          # bruit blanc du gyroscope à 50 Hz (rad/s), soit 0,23 °/s
                bruit_facteur=1.0)        # multiplicateur de bruit (test de robustesse)


def imu_virtuelle(theta_f, phi_f, theta_u, phi_u, torsion, montage, rng):
    """Mesures brutes d'un MPU-6050 posé sur l'avant-bras, à partir du mouvement du bras échantillonné à 200 Hz.

    theta_f, phi_f : élévation et azimut de l'avant-bras (rad) ; theta_u, phi_u : idem pour le bras (épaule -> coude) ;
    torsion : rotation de l'avant-bras autour de son axe (pronation / supination, rad).
    Renvoie un tableau (N, 6) d'entiers 16 bits à 50 Hz : ax, ay, az, gx, gy, gz en unités du capteur (LSB).

    Axes du capteur : x le long de l'avant-bras vers la main ; y l'axe autour duquel le bras tourne quand on le lève
    sur le côté ; z la normale de la carte (vers l'extérieur quand le bras pend).
    La physique utilisée :
        accéléromètre = accélération du capteur - pesanteur, exprimée dans les axes du capteur ;
        gyroscope     = vitesse de rotation de l'avant-bras, exprimée dans les axes du capteur.
    Au repos, bras pendant, on lit donc ax = -g : c'est la loi « la gravité donne l'angle » du guide."""
    fe = FE_INTERNE
    d_f, d_u = direction(theta_f, phi_f), direction(theta_u, phi_u)
    # Repère local sur la sphère : e_theta (sens de la montée) et e_phi (axe de rotation de la montée)
    e_theta = np.stack([np.cos(theta_f) * np.sin(phi_f), np.sin(theta_f), np.cos(theta_f) * np.cos(phi_f)], axis=-1)
    e_phi = np.stack([np.cos(phi_f), np.zeros_like(phi_f), -np.sin(phi_f)], axis=-1)
    # Un capteur collé sur l'avant-bras ne « vrille » pas tout seul : on compense la rotation du repère local
    # (transport parallèle sur la sphère), puis on ajoute la vraie torsion de l'avant-bras et la rotation du montage.
    transport = np.cumsum(np.gradient(np.unwrap(phi_f)) * np.cos(theta_f))
    gamma = transport + torsion + montage["rotation_montage"]
    y_s = np.cos(gamma)[:, None] * e_phi + np.sin(gamma)[:, None] * e_theta
    z_s = -np.sin(gamma)[:, None] * e_phi + np.cos(gamma)[:, None] * e_theta
    # Position du capteur : épaule fixe + bras + une partie de l'avant-bras
    position = montage["longueur_bras"] * d_u + montage["position_capteur"] * d_f
    acceleration = _derivee(_derivee(position, fe), fe)            # m/s²
    force = acceleration - G_MONDE                                 # ce que ressent l'accéléromètre (repère du monde)
    rotation = np.cross(d_f, _derivee(d_f, fe)) + _derivee(gamma - transport, fe)[:, None] * d_f   # rad/s (monde)
    acc = np.stack([np.sum(force * d_f, 1), np.sum(force * y_s, 1), np.sum(force * z_s, 1)], axis=1)
    gyr = np.stack([np.sum(rotation * d_f, 1), np.sum(rotation * y_s, 1), np.sum(rotation * z_s, 1)], axis=1)
    # Défaut d'alignement de la carte : deux petites rotations (autour de y puis de z)
    a, b = montage["inclinaison"]
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    acc, gyr = acc @ (rz @ ry).T, gyr @ (rz @ ry).T
    # Filtre interne du capteur (moyenne sur 4 points : coupe au-dessus de 50 Hz) puis un échantillon sur 4 -> 50 Hz
    pas = fe // FE
    n = (len(acc) // pas) * pas
    acc = acc[:n].reshape(-1, pas, 3).mean(1)
    gyr = gyr[:n].reshape(-1, pas, 3).mean(1)
    # Défauts du capteur : gain, biais, bruit
    k = montage["bruit_facteur"]
    acc = montage["gain_acc"] * acc + np.array(montage["biais_acc"]) + rng.normal(0, montage["bruit_acc"] * k, acc.shape)
    gyr = montage["gain_gyr"] * gyr + np.array(montage["biais_gyr"]) + rng.normal(0, montage["bruit_gyr"] * k, gyr.shape)
    # Conversion en entiers 16 bits, avec saturation, comme dans les registres du MPU-6050
    brut_acc = np.clip(np.round(acc / G * ACC_LSB_PAR_G), -32768, 32767)
    brut_gyr = np.clip(np.round(np.degrees(gyr) * GYR_LSB_PAR_DPS), -32768, 32767)
    return np.concatenate([brut_acc, brut_gyr], axis=1).astype(np.int16)


# ---------------------------------------------------------------------------------------------------------------
# 4. Ultrason HC-SR04 : d = c t / 2, avec c qui dépend de la température
# ---------------------------------------------------------------------------------------------------------------
def vitesse_son(temperature_c):
    "Vitesse du son dans l'air (m/s) : approximation usuelle 331,3 + 0,606 T."
    return 331.3 + 0.606 * temperature_c


def echo_ultrason(distance_m, temperature_c, rng=None):
    "Durée de l'écho (s) renvoyée par le HC-SR04 pour une distance réelle ; None hors de la plage 2 cm - 4 m."
    if not (0.02 <= distance_m <= 4.0):
        return None
    bruit = 0.0 if rng is None else rng.normal(0, 0.003)          # environ 3 mm de bruit de mesure
    return 2 * (distance_m + bruit) / vitesse_son(temperature_c)


def distance_ultrason(t_echo, temperature_supposee_c=20.0):
    "Distance calculée par la carte à partir de la durée de l'écho : d = c t / 2."
    return None if t_echo is None else vitesse_son(temperature_supposee_c) * t_echo / 2
