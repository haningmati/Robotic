"""Données du projet : répétitions réelles (REHAB24-6), personnes simulées, et flux de capteur étiquetés.

Deux sources de mouvement, au choix :
  * "rehab"   : la forme de chaque geste vient d'une VRAIE répétition d'abduction du bras (REHAB24-6, 8 personnes) ;
                l'amplitude et la durée sont ensuite réglées selon la classe voulue (rejeu + mise à l'échelle) ;
  * "minjerk" : la forme vient du modèle de jerk minimal du guide (section 6), avec des défauts ajoutés.
Dans les deux cas, le capteur est virtuel (movewise/physique.py) : il n'existe pas encore de mesures MPU-6050 réelles.
"""
import os
import numpy as np
from scipy.signal import savgol_filter, butter, filtfilt
from .config import DONNEES, FE, CLASSES, CORRECTE, AMPLITUDE, RAPIDE, REPOS, AUTRE
from . import physique as P

FI = P.FE_INTERNE                       # 200 Hz : cadence interne du mouvement
TYPES_AUTRE = ["flexion_avant", "main_tete", "balancement", "torsion", "atteindre", "secousse", "demi_geste"]


# ---------------------------------------------------------------------------------------------------------------
# 1. Les répétitions réelles : gabarits de mouvement
# ---------------------------------------------------------------------------------------------------------------
def _reechantillonner(x, fe_source, fe_cible):
    "Interpolation linéaire d'un signal (ou d'un tableau de signaux) vers une autre fréquence."
    n = int(round((len(x) - 1) * fe_cible / fe_source)) + 1
    t_cible = np.arange(n) / fe_cible; t_source = np.arange(len(x)) / fe_source
    if x.ndim == 1:
        return np.interp(t_cible, t_source, x)
    return np.stack([np.interp(t_cible, t_source, x[:, k]) for k in range(x.shape[1])], axis=1)


def charger_rehab(chemin=None):
    """Lit les 88 répétitions réelles et renvoie une liste de gabarits (un par répétition) à 200 Hz.

    Chaque gabarit contient : personne, correct (étiquette du kinésithérapeute), theta_f / theta_u (élévation de
    l'avant-bras et du bras, rad), phi_f / phi_u (azimuts, rad), et les mesures de la montée (repos, amplitude, durée)."""
    chemin = chemin or os.path.join(DONNEES, "rehab24_6_ex1_bras.npz")
    z = np.load(chemin, allow_pickle=False)
    fps = int(z["fps"]); gabarits = []
    for k in range(len(z["personne"])):
        a, n = int(z["debut"][k]), int(z["longueur"][k])
        angles = []
        for nom in ("avant_bras", "bras"):
            d = z[nom][a:a + n].astype(float)
            d = savgol_filter(d, 9, 3, axis=0)                               # lissage léger (0,3 s) du bruit de pose
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            theta, phi = P.angles(d)
            visible = theta > np.radians(25)                                 # l'azimut n'a de sens que si le bras est levé
            if visible.any():                                                # ailleurs on garde la valeur la plus proche
                idx = np.arange(n); proche = idx[visible][np.abs(idx[:, None] - idx[visible][None, :]).argmin(1)]
                phi = phi[proche]
            angles += [_reechantillonner(theta, fps, FI), _reechantillonner(savgol_filter(phi, 9, 2), fps, FI)]
        theta_f, phi_f, theta_u, phi_u = angles
        repos = float(np.median(np.r_[theta_f[:20], theta_f[-20:]]))
        t = np.arange(len(theta_f)) / FI
        i_max = int(np.argmax(theta_f))
        amp, duree, r, e_mj = P.indicateurs_montee(t[: i_max + 1], np.degrees(theta_f[: i_max + 1]), np.degrees(repos))
        gabarits.append(dict(personne=int(z["personne"][k]), correct=int(z["correct"][k]), video=str(z["video"][k]),
                             theta_f=theta_f, phi_f=phi_f, theta_u=theta_u, phi_u=phi_u, repos=repos,
                             repos_u=float(np.median(np.r_[theta_u[:20], theta_u[-20:]])),
                             amplitude=np.radians(amp), duree_montee=duree, r=r, e_mj=e_mj, duree=len(theta_f) / FI))
    return gabarits


# ---------------------------------------------------------------------------------------------------------------
# 2. Les personnes : chacune a sa façon de bouger et son montage du capteur
# ---------------------------------------------------------------------------------------------------------------
def creer_personne(identifiant, rng, source="rehab", gabarits=None):
    "Tire au hasard les habitudes d'une personne (amplitude, tempo, plan du geste, tremblement) et son capteur."
    p = dict(id=identifiant, source=source,
             repos=np.radians(rng.uniform(8, 20)),                  # angle du bras au repos
             amplitude_correcte=np.radians(rng.uniform(78, 98)),    # amplitude d'une bonne répétition
             part_insuffisante=rng.uniform(0.46, 0.62),             # son geste « insuffisant » en fraction du bon geste
             duree_montee=rng.uniform(1.5, 2.8),                    # durée normale d'une montée (s)
             duree_rapide=rng.uniform(0.50, 0.85),                  # durée d'une montée « trop rapide » (s)
             palier=rng.uniform(0.2, 0.9),                          # pause en haut (s)
             azimut=np.radians(rng.uniform(0, 35)),                 # plan du geste : entre le côté pur et le plan de l'omoplate
             coude=np.radians(rng.uniform(0, 14)),                  # coude légèrement fléchi : l'avant-bras n'est pas dans l'axe du bras
             torsion_par_rad=rng.normal(0.15, 0.15),                # l'avant-bras tourne un peu sur lui-même pendant la montée
             tremblement=np.radians(rng.uniform(0.004, 0.02)),      # tremblement physiologique (8 à 10 Hz) : quelques centièmes de degré
             asymetrie=rng.normal(1.0, 0.12),                       # profil de vitesse plus ou moins symétrique
             a_coups=rng.uniform(0.0, 0.35),                        # tendance aux gestes saccadés (sous-mouvements)
             pause=rng.uniform(1.4, 3.0))                           # repos entre deux répétitions (s)
    if source == "rehab":
        g = [x for x in gabarits if x["personne"] == identifiant and x["correct"] == 1]
        p["gabarits"] = g
        amplitudes = np.array([x["amplitude"] for x in gabarits if x["correct"] == 1])
        # la variabilité réelle entre personnes est conservée : une personne qui lève haut dans REHAB24-6 lève haut ici
        p["amplitude_correcte"] = np.radians(86) * float(np.clip(np.mean([x["amplitude"] for x in g]) / np.median(amplitudes), 0.85, 1.18))
        p["repos"] = float(np.clip(np.mean([x["repos"] for x in g]), np.radians(6), np.radians(22)))
    m = P.montage_par_defaut()
    m.update(longueur_bras=rng.uniform(0.27, 0.33), position_capteur=rng.uniform(0.10, 0.20),
             rotation_montage=np.radians(rng.normal(0, 12)), inclinaison=tuple(np.radians(rng.normal(0, 3, 2))),
             biais_acc=tuple(rng.normal(0, 0.25, 3)), biais_gyr=tuple(np.radians(rng.normal(0, 1.2, 3))),
             gain_acc=rng.normal(1, 0.015), gain_gyr=rng.normal(1, 0.015))
    p["montage"] = m
    return p


# ---------------------------------------------------------------------------------------------------------------
# 3. Les événements : une répétition, ou un autre mouvement
# ---------------------------------------------------------------------------------------------------------------
def _rampe(n, bord):
    "Fenêtre qui vaut 0 aux deux bouts et 1 au milieu (raccord doux sur `bord` points)."
    w = np.ones(n); b = min(bord, n // 2)
    if b > 0:
        r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, b)); w[:b] = r; w[-b:] = r[::-1]
    return w


def _leve(d_theta):
    "Vaut 0 quand le bras pend et 1 dès qu'il est levé de 30° (transition douce) : sert à raccorder l'azimut."
    x = np.clip(np.abs(d_theta) / np.radians(30), 0, 1)
    return x * x * (3 - 2 * x)


def _evenement_rehab(p, classe, rng):
    "Une répétition construite sur une VRAIE répétition de cette personne : forme réelle, amplitude et tempo réglés."
    g = p["gabarits"][rng.integers(len(p["gabarits"]))]
    propre = float(np.clip(g["amplitude"] / np.mean([x["amplitude"] for x in p["gabarits"]]), 0.85, 1.15))   # variabilité réelle d'un geste à l'autre
    if classe == CORRECTE:
        amplitude = p["amplitude_correcte"] * propre * rng.normal(1, 0.04); echelle = float(np.exp(rng.normal(0, 0.08)))
    elif classe == AMPLITUDE:
        amplitude = p["amplitude_correcte"] * (p["part_insuffisante"] + rng.normal(0, 0.07)); echelle = rng.uniform(0.75, 1.05)
    else:                                                                             # TROP_RAPIDE
        amplitude = p["amplitude_correcte"] * rng.uniform(0.85, 1.10)
        echelle = p["duree_rapide"] * float(np.exp(rng.normal(0, 0.15))) / g["duree_montee"]
    amplitude = max(amplitude, np.radians(15))
    n = max(int(len(g["theta_f"]) * echelle), 40)
    s = np.linspace(0, len(g["theta_f"]) - 1, n); i = np.arange(len(g["theta_f"]))
    gain = amplitude / g["amplitude"]
    forme_f = np.interp(s, i, g["theta_f"] - g["repos"]); forme_u = np.interp(s, i, g["theta_u"] - g["repos_u"])
    ligne = np.linspace(0, 1, n)                                                      # on retire le petit décalage début/fin
    forme_f -= forme_f[0] + (forme_f[-1] - forme_f[0]) * ligne
    forme_u -= forme_u[0] + (forme_u[-1] - forme_u[0]) * ligne
    d_theta_f = gain * forme_f
    w = _leve(d_theta_f)                                        # le plan du geste s'installe à mesure que le bras se lève
    phi_f = p["azimut"] + w * (np.interp(s, i, g["phi_f"]) - p["azimut"])
    phi_u = p["azimut"] + w * (np.interp(s, i, g["phi_u"]) - p["azimut"])
    torsion = p["torsion_par_rad"] * d_theta_f
    i_max = int(np.argmax(d_theta_f))
    _, duree, _, _ = P.indicateurs_montee(np.arange(i_max + 1) / FI, np.degrees(d_theta_f[: i_max + 1]), 0.0)
    return dict(d_theta_f=d_theta_f, d_theta_u=gain * forme_u, phi_f=phi_f, phi_u=phi_u, torsion=torsion,
                amplitude=float(np.degrees(d_theta_f.max())), duree_montee=float(duree), type=CLASSES[classe])


def _montee_lisse(n, rng, p, a_coups=True):
    "Montée de 0 à 1 en n points : jerk minimal, déformé par l'asymétrie et les à-coups de la personne."
    s = np.linspace(0, 1, n) ** max(0.6, p["asymetrie"] + rng.normal(0, 0.05))
    u = P.jerk_minimal(s)
    if a_coups and rng.random() < p["a_coups"]:                       # sous-mouvement : le geste se fait en deux temps
        part = rng.uniform(0.25, 0.5); coupe = rng.uniform(0.35, 0.6)
        u = (1 - part) * u + part * P.jerk_minimal((np.linspace(0, 1, n) - coupe) / (1 - coupe))
    return u


def _evenement_minjerk(p, classe, rng):
    "Une répétition construite sur le modèle de jerk minimal (guide, section 6) : montée, palier, descente."
    if classe == CORRECTE:
        amplitude = p["amplitude_correcte"] * rng.normal(1, 0.07); duree = p["duree_montee"] * float(np.exp(rng.normal(0, 0.12)))
        palier = p["palier"] * rng.uniform(0.6, 1.4)
    elif classe == AMPLITUDE:
        amplitude = p["amplitude_correcte"] * (p["part_insuffisante"] + rng.normal(0, 0.07))
        duree = p["duree_montee"] * rng.uniform(0.75, 1.05); palier = p["palier"] * rng.uniform(0.6, 1.4)
    else:
        amplitude = p["amplitude_correcte"] * rng.uniform(0.85, 1.10); duree = p["duree_rapide"] * float(np.exp(rng.normal(0, 0.15)))
        palier = rng.uniform(0.05, 0.3)
    amplitude = max(amplitude, np.radians(15))
    n_m, n_p, n_d = int(duree * FI), int(palier * FI), int(duree * rng.uniform(0.8, 1.3) * FI)
    u = np.r_[_montee_lisse(n_m, rng, p), np.ones(n_p), _montee_lisse(n_d, rng, p)[::-1]]
    d_theta_f = amplitude * u
    n = len(u)
    phi = p["azimut"] + np.radians(rng.normal(0, 4)) + np.radians(rng.normal(0, 3)) * u
    i_max = int(np.argmax(d_theta_f))
    _, t_mes, _, _ = P.indicateurs_montee(np.arange(i_max + 1) / FI, np.degrees(d_theta_f[: i_max + 1]), 0.0)
    return dict(d_theta_f=d_theta_f, d_theta_u=d_theta_f - p["coude"] * u * rng.uniform(0.5, 1.2), phi_f=phi * np.ones(n),
                phi_u=phi * np.ones(n), torsion=p["torsion_par_rad"] * d_theta_f,
                amplitude=float(np.degrees(amplitude)), duree_montee=float(t_mes), type=CLASSES[classe])


def _evenement_autre(p, rng, type_=None):
    "Un mouvement qui n'est PAS l'exercice : la classe AUTRE du cahier des charges."
    type_ = type_ or TYPES_AUTRE[rng.integers(len(TYPES_AUTRE))]
    az = p["azimut"]

    def profil(amplitude, duree, palier, a_coups=False):
        n_m, n_p = max(int(duree * FI), 20), int(palier * FI)
        return amplitude * np.r_[_montee_lisse(n_m, rng, p, a_coups), np.ones(n_p), _montee_lisse(n_m, rng, p, a_coups)[::-1]]

    if type_ == "flexion_avant":                      # bras levé vers l'avant au lieu du côté
        d = profil(np.radians(rng.uniform(55, 100)), rng.uniform(1.0, 2.4), rng.uniform(0.2, 0.8)); n = len(d)
        phi = np.radians(rng.uniform(75, 105)) * np.ones(n); d_u = d * 1.0; tors = 0.1 * d
    elif type_ == "main_tete":                        # la main va à la tête : c'est le coude qui plie
        d = profil(np.radians(rng.uniform(110, 145)), rng.uniform(0.7, 1.2), rng.uniform(0.8, 1.8)); n = len(d)
        t = np.arange(n) / FI
        d = d + np.radians(4) * np.sin(2 * np.pi * 3.2 * t) * (d > 0.9 * d.max())
        phi = np.radians(rng.uniform(40, 80)) * np.ones(n); d_u = d * rng.uniform(0.3, 0.45); tors = rng.uniform(0.3, 0.7) * d
    elif type_ == "balancement":                      # bras qui se balance comme en marchant
        n = int(rng.uniform(3, 4.5) * FI); t = np.arange(n) / FI
        d = np.radians(rng.uniform(12, 24)) * np.sin(2 * np.pi * rng.uniform(0.8, 1.1) * t) * _rampe(n, FI // 2)
        d = np.abs(d) if rng.random() < 0.5 else d * 0.5 + np.abs(d) * 0.5
        phi = np.radians(90) * np.ones(n); d_u = d; tors = np.zeros(n)
    elif type_ == "torsion":                          # l'avant-bras tourne sur lui-même sans se lever
        n = int(rng.uniform(2, 3.2) * FI); t = np.arange(n) / FI; w = _rampe(n, FI // 2)
        d = np.radians(rng.uniform(4, 14)) * w; phi = az * np.ones(n); d_u = d * 0.5
        tors = np.radians(rng.uniform(50, 80)) * np.sin(2 * np.pi * rng.uniform(0.6, 1.0) * t) * w
    elif type_ == "atteindre":                        # attraper un objet devant soi
        d = profil(np.radians(rng.uniform(35, 60)), rng.uniform(0.45, 0.7), rng.uniform(0.8, 1.5), a_coups=True); n = len(d)
        phi = np.radians(rng.uniform(55, 90)) * np.ones(n); d_u = d * rng.uniform(0.6, 0.9); tors = rng.uniform(-0.5, 0.5) * d
    elif type_ == "secousse":                         # bras secoué
        n = int(rng.uniform(1.4, 2.2) * FI); t = np.arange(n) / FI; w = _rampe(n, FI // 4)
        d = np.radians(rng.uniform(3, 6)) * (1 + np.sin(2 * np.pi * rng.uniform(3.5, 5) * t)) * w
        phi = az * np.ones(n); d_u = d * 0.7; tors = np.radians(8) * np.sin(2 * np.pi * 4.0 * t) * w
    else:                                             # demi_geste : le patient commence puis renonce
        d = profil(np.radians(rng.uniform(16, 30)), rng.uniform(0.5, 1.0), rng.uniform(0.0, 0.3)); n = len(d)
        phi = az * np.ones(n); d_u = d; tors = np.zeros(n)
    phi = az + _leve(d) * (phi - az)                              # le plan du geste s'installe à mesure que le bras se lève
    return dict(d_theta_f=d, d_theta_u=d_u, phi_f=phi, phi_u=phi, torsion=tors, amplitude=float(np.degrees(d.max())),
                duree_montee=0.0, type=type_)


def creer_evenement(p, classe, rng, type_autre=None):
    "Fabrique un événement de la classe demandée pour la personne p."
    if classe == AUTRE:
        return _evenement_autre(p, rng, type_autre)
    return _evenement_rehab(p, classe, rng) if p["source"] == "rehab" else _evenement_minjerk(p, classe, rng)


# ---------------------------------------------------------------------------------------------------------------
# 4. Le flux : une série d'événements séparés par du repos, vue par le capteur
# ---------------------------------------------------------------------------------------------------------------
def _repos(n, p, rng):
    "Petits mouvements du bras au repos : balancement lent de la posture (moins de 1 Hz, environ 0,8° d'écart type)."
    if n < 30:
        return np.zeros(n)
    b_, a_ = butter(2, 0.7 / (FI / 2))
    lent = filtfilt(b_, a_, rng.normal(0, 1, n + 2 * FI))[FI:FI + n]      # bruit blanc filtré : mouvement lent et lisse
    return np.radians(0.8) * lent / (np.std(lent) + 1e-9)


def creer_flux(p, programme, rng, montage=None, repos_initial=2.5, pause=None, bords_calmes=False):
    """Construit un flux continu pour la personne p.

    programme : liste de classes (ex. [CORRECTE] * 10) ou de couples (AUTRE, "torsion"), ou de nombres négatifs -n pour
    « n secondes de repos ». pause : repos après chaque événement (par défaut, l'habitude de la personne).
    Renvoie un dictionnaire :
        brut       (N, 6) int16 à 50 Hz : ce que lit l'Arduino (ax, ay, az, gx, gy, gz) ;
        theta      angle vrai de l'avant-bras à 50 Hz (degrés), phi son azimut, theta_bras celui du bras ;
        etiquette  classe vraie de chaque échantillon ; evenements : liste (début, fin, classe, type, amplitude, durée)."""
    morceaux, evenements, curseur = [], [], 0

    def ajouter_repos(duree):
        nonlocal curseur
        n = int(duree * FI); z = np.zeros(n)
        morceaux.append(dict(d_theta_f=z, d_theta_u=z, phi_f=p["azimut"] + z, phi_u=p["azimut"] + z, torsion=z)); curseur += n

    ajouter_repos(repos_initial)
    for item in programme:
        if not isinstance(item, tuple) and item < 0:
            ajouter_repos(-item); continue
        classe, type_autre = (item if isinstance(item, tuple) else (item, None))
        if classe == REPOS:
            ajouter_repos(rng.uniform(4, 8)); continue
        ev = creer_evenement(p, classe, rng, type_autre)
        n = len(ev["d_theta_f"])
        evenements.append(dict(debut=curseur / FI, fin=(curseur + n) / FI, classe=classe, type=ev["type"],
                               amplitude=ev["amplitude"], duree_montee=ev["duree_montee"]))
        morceaux.append(ev); curseur += n
        ajouter_repos(p["pause"] * rng.uniform(0.7, 1.4) if pause is None else pause)
    # Un bras humain ne bouge pas plus vite que quelques hertz : on retire ce qui dépasse 8 Hz (bruit de la capture
    # de mouvement amplifié par l'accélération du geste, raccords entre morceaux)
    b_, a_ = butter(2, 8.0 / (FI / 2))
    cle = lambda k: filtfilt(b_, a_, np.concatenate([m[k] for m in morceaux]))
    n = curseur; t = np.arange(n) / FI
    derive = _repos(n, p, rng)
    if bords_calmes:                                  # morceaux mis bout à bout en direct : pas de saut aux raccords
        derive = derive * _rampe(n, int(0.3 * FI))
    tremble = p["tremblement"] * np.sin(2 * np.pi * rng.uniform(8, 10) * t + rng.uniform(0, 6.28)) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.3 * t))
    theta_f = np.clip(p["repos"] + derive + tremble + cle("d_theta_f"), np.radians(1), np.radians(179))
    theta_u = np.clip(p["repos"] * 0.8 + derive + cle("d_theta_u"), np.radians(1), np.radians(179))
    phi_f, phi_u, torsion = cle("phi_f"), cle("phi_u"), cle("torsion")
    brut = P.imu_virtuelle(theta_f, phi_f, theta_u, phi_u, torsion, montage or p["montage"], rng)
    pas = FI // FE; m = len(brut)
    etiquette = np.full(m, REPOS, np.int8); numero = np.full(m, -1, np.int32)
    for k, ev in enumerate(evenements):
        a, b = int(round(ev["debut"] * FE)), int(round(ev["fin"] * FE))
        etiquette[a:b] = ev["classe"]; numero[a:b] = k
    return dict(brut=brut, theta=np.degrees(theta_f[::pas][:m]), theta_bras=np.degrees(theta_u[::pas][:m]),
                phi=np.degrees(phi_f[::pas][:m]), torsion=np.degrees(torsion[::pas][:m]), etiquette=etiquette,
                numero=numero, evenements=evenements, personne=p["id"], repos=float(np.degrees(p["repos"])))


def creer_jeu(source="rehab", graine=0, n_personnes=6, series_par_classe=3, repetitions=10):
    """Le jeu de données du cahier des charges : personnes x 5 classes x 3 séries de 10 répétitions.

    Renvoie (personnes, flux) : flux est une liste de dictionnaires (voir creer_flux) avec en plus 'serie' et 'classe_serie'."""
    rng = np.random.default_rng(graine)
    if source == "rehab":
        gabarits = charger_rehab()
        ids = sorted({g["personne"] for g in gabarits})
        personnes = [creer_personne(i, rng, "rehab", gabarits) for i in ids]
    else:
        personnes = [creer_personne(i + 1, rng, "minjerk") for i in range(n_personnes)]
    flux = []
    for p in personnes:
        for classe in range(5):
            for serie in range(series_par_classe):
                montage = dict(p["montage"])                       # le capteur est reposé à chaque série : léger décalage
                montage["rotation_montage"] += np.radians(rng.normal(0, 4))
                if classe == REPOS:
                    programme = [-rng.uniform(35, 45)]
                elif classe == AUTRE:
                    programme = [(AUTRE, None)] * repetitions
                else:
                    programme = [classe] * repetitions
                f = creer_flux(p, programme, rng, montage)
                f["serie"], f["classe_serie"] = serie, classe
                flux.append(f)
    return personnes, flux
