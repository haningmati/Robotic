"""Simulateur temps réel de MoveWise Coach : le patient, le capteur, l'Arduino, la tourelle et la caméra.

Deux classes :
  * Simulation : tout ce qui se passe toutes les 20 ms (aucun affichage : testable sans écran) ;
  * la fonction simulateur() : la fenêtre Pygame, le clavier, la démonstration automatique.
Rien n'est « truqué » : l'Arduino simulé ne reçoit que les 6 entiers du MPU-6050 virtuel, et exécute la même chaîne
que le code C de la carte (movewise/chaine.py = arduino/movewise/movewise_core.h).
"""
import os, json, math, time, collections
import numpy as np
from .config import *
from . import decision as DEC, patient as PA, robot as R

HISTORIQUE = 12 * FE                                     # 12 s de courbes à l'écran
COULEUR_LED = {CORRECTE: (40, 200, 80), AMPLITUDE: (255, 150, 0), RAPIDE: (255, 150, 0)}
T_CALCUL_DEFAUT = dict(B=0.0067, C=0.0042, A=0.0016)    # temps de calcul de la carte (s) si budgets_avr.json est absent


def temps_calcul_carte():
    "Temps de calcul mesuré sur l'ATmega328P simulé (4_budgets_avr.py) : échantillon + descripteurs + réseau."
    try:
        b = json.load(open(os.path.join(RESULTATS, "budgets_avr.json"), encoding="utf-8"))
        t = {v: (b[v]["pas_moyen_us"] + b[v]["descripteurs_max_us"] + b[v]["reseau_max_us"]) / 1e6 for v in "BC"}
        t["A"] = (b["C"]["pas_moyen_us"] + b["C"]["descripteurs_max_us"]) / 1e6
        return t
    except Exception:
        return dict(T_CALCUL_DEFAUT)


class Simulation:
    def __init__(self, patient=None, mode="C", graine=2, scenario=None):
        self.rng = np.random.default_rng(graine)
        self.modele = DEC.charger_modele()
        self.patient = patient or PA.PatientVirtuel(8, graine)
        self.reel = isinstance(self.patient, PA.PatientWebcam)
        self.mode = mode; self.decideur = DEC.Decideur(self.modele, mode)
        self.t_calcul = temps_calcul_carte()
        self.tourelle = R.Tourelle(); self.ultrason = R.Ultrason(self.rng); self.vision = R.Vision(self.rng)
        self.t = 0.0; self.k = 0
        self.x, self.d = 0.0, DISTANCE_CIBLE              # position du patient (m)
        self.vx = self.vd = 0.0                           # déplacement en cours (m/s)
        self.imu_branche = True; self.t_derniere_mesure = 0.0; self.capteur_perdu = False
        self.distance_mesuree = DISTANCE_CIBLE; self.securite = ("OK", "Distance correcte"); self.t_ultrason = 0.0
        self.led = (60, 60, 60); self.t_led = -1.0; self.bip_jusqua = -1.0; self.bips = 0
        self.actions = []                                 # actions en attente : (instant, fonction)
        self.verdict = None                               # dernier verdict : dictionnaire
        self.compteur = {CORRECTE: 0, AMPLITUDE: 0, RAPIDE: 0, AUTRE: 0}; self.suspendus = 0
        self.journal = []; self.pause = False
        self.rotation_capteur = 0; self.bruit = 1.0
        self.mesures = dict(t=[], latence_ms=[], mode=[], classe=[], vrai=[], conf=[], A=[], T=[], r=[], e_mj=[], verifie=[])
        self.angles = dict(t=[], imu=[], camera=[], vrai=[])          # paires IMU / caméra pour Bland-Altman
        self.vision_mesures = dict(t=[], latence_ms=[], lieu=[])
        h = lambda: collections.deque(maxlen=HISTORIQUE)
        self.h = dict(t=h(), vrai=h(), imu=h(), repos=h(), etat=h(), brut=h(), classe_vraie=h())
        self.h_fenetres = collections.deque(maxlen=14)    # (instant, classe, confiance) des dernières fenêtres
        self.h_camera = collections.deque(maxlen=140)     # (instant, angle caméra)
        self.h_theta_imu = collections.deque(maxlen=FE)   # pour comparer l'IMU à la caméra au même instant
        self.t_retour_vrai = None; self.haut_vrai = False # fin vraie du geste (angle vrai repassé sous repos + 7°)
        self.classe_geste = None; self.amp_cam = 0.0; self.en_attente_de_fin = None
        self.scenario = sorted(scenario or [], key=lambda a: a[0]); self.i_scenario = 0
        self.noter("Démarrage : calibration (1 s sans bouger)")

    # ---- petits outils ---------------------------------------------------------------------------------------------
    def noter(self, texte):
        ligne = f"{self.t:6.1f} s  {texte}"
        self.journal.append(ligne)

    def geste(self, classe, type_autre=None):
        self.patient.demander(classe, type_autre)

    def changer_mode(self, mode=None):
        ordre = ["C", "B", "A"]
        self.mode = mode or ordre[(ordre.index(self.mode) + 1) % 3]
        self.decideur.mode = self.mode; self.decideur.serie = []
        self.noter(f"MODE {self.mode} : " + {"C": "IA + physique (machine à états + réseau C)", "B": "IA seule (fenêtres de 2 s, cahier d'origine)",
                                              "A": "règles seules (seuils A_min, T_min)"}[self.mode])

    def tourner_capteur(self, degres=None):
        self.rotation_capteur = degres if degres is not None else {0: 30, 30: 90, 90: 0}[self.rotation_capteur]
        base = self.patient.personne["montage"]["rotation_montage"] if not self.reel else 0.0
        self.patient.montage["rotation_montage"] = base + math.radians(self.rotation_capteur)
        if not self.reel: self.patient.maj_montage()
        self.noter(f"Capteur tourné de {self.rotation_capteur}° autour de l'avant-bras")

    def regler_bruit(self, k=None):
        self.bruit = k if k is not None else (3.0 if self.bruit == 1.0 else 1.0)
        self.patient.montage["bruit_facteur"] = self.bruit
        if not self.reel: self.patient.maj_montage()
        self.noter(f"Bruit du capteur x {self.bruit:g}")

    def brancher_imu(self, branche=None):
        self.imu_branche = (not self.imu_branche) if branche is None else branche
        self.noter("Capteur IMU rebranché" if self.imu_branche else "Capteur IMU DÉBRANCHÉ (panne simulée)")

    def changer_lieu(self, lieu=None):
        self.vision.lieu = lieu or ("fog" if self.vision.lieu == "edge" else "edge")
        self.noter(f"Vision calculée en {self.vision.lieu.upper()}")

    def _appliquer(self, action):
        nom, *a = action
        if nom == "geste": self.geste(*a)
        elif nom == "mode": self.changer_mode(*a)
        elif nom == "vision": self.changer_lieu(*a)
        elif nom == "capteur": self.tourner_capteur(*a)
        elif nom == "bruit": self.regler_bruit(*a)
        elif nom == "imu": self.brancher_imu(*a)
        elif nom == "deplacer": self.vx, self.vd = a[0], a[1]
        elif nom == "bras":
            self.patient.bras_gauche = (a[0] == "gauche"); self.noter(f"Capteur sur le bras {a[0]}")
        elif nom == "note": self.noter(a[0])

    # ---- un pas de 20 ms ---------------------------------------------------------------------------------------------
    def tic(self):
        if self.pause:
            return
        self.t += DT; self.k += 1; t = self.t
        while self.i_scenario < len(self.scenario) and self.scenario[self.i_scenario][0] <= t:
            self._appliquer(self.scenario[self.i_scenario][1:]); self.i_scenario += 1
        self.x = max(-1.6, min(1.6, self.x + self.vx * DT)); self.d = max(0.5, min(3.2, self.d + self.vd * DT))
        e = self.patient.echantillon()
        ch = self.decideur.chaine
        # ---- fin vraie du geste (pour mesurer la latence depuis l'événement, et non depuis la fin de fenêtre)
        if e["theta"] is not None and not self.reel:
            repos_vrai = math.degrees(self.patient.personne["repos"])
            if e["theta"] > repos_vrai + SEUIL_DEPART_DEG:
                self.haut_vrai = True; self.classe_geste = e["classe"] if e["classe"] != REPOS else self.classe_geste
            elif self.haut_vrai and e["theta"] < repos_vrai + SEUIL_RETOUR_DEG:
                self.haut_vrai = False; self.t_retour_vrai = t
                if self.en_attente_de_fin:                # un verdict déjà rendu attendait cette fin : retard négatif (avance)
                    i, t_action = self.en_attente_de_fin; self.en_attente_de_fin = None
                    if i < len(self.mesures["latence_ms"]):
                        self.mesures["latence_ms"][i] = 1000 * (t_action - t)
                        if self.verdict: self.verdict["latence"] = 1000 * (t_action - t)
                    self.t_retour_vrai = None
        # ---- l'Arduino lit le capteur (sauf si le fil est débranché)
        s = {}
        if self.imu_branche:
            if self.capteur_perdu:                        # le capteur revient : on recalibre, comme au démarrage
                self.capteur_perdu = False; self.decideur = DEC.Decideur(self.modele, self.mode); ch = self.decideur.chaine; self.t_led = -1.0
                self.noter("Capteur retrouvé : nouvelle calibration (1 s sans bouger)")
            etait_pret = ch.pret
            s = self.decideur.pas(e["brut"]); self.t_derniere_mesure = t
            if ch.pret and not etait_pret:
                self.noter(f"Calibration terminée : angle de repos {ch.repos:.0f}°")
        elif t - self.t_derniere_mesure > 0.5 and not self.capteur_perdu:
            self.capteur_perdu = True; self.led = (200, 40, 40); self.t_led = t + 1e9
            self.noter("SÉCURITÉ : plus de mesures depuis 0,5 s -> analyse arrêtée, LED rouge")
        if "fenetre" in s:
            self.h_fenetres.append((t, s["fenetre"][0], s["fenetre"][1]))
        if "verdict" in s:
            self._verdict(s["verdict"], ch, t)
        # ---- actions différées (temps de calcul de la carte)
        while self.actions and self.actions[0][0] <= t:
            self.actions.pop(0)[1]()
        if self.t_led < t and not self.capteur_perdu:
            self.led = (60, 60, 60)
        # ---- ultrason : 2 mesures par seconde
        if t >= self.t_ultrason:
            self.t_ultrason = t + 0.5
            cap = math.degrees(math.atan2(self.x, self.d))
            self.distance_mesuree = self.ultrason.mesurer(math.hypot(self.x, self.d), cap - self.tourelle.pan)
        # ---- vision (Raspberry) : pose en retard, suivi par la tourelle, angle de référence
        theta_vrai = e["theta"] if e["theta"] is not None else ch.theta
        cam_reelle = self.patient.theta_image if self.reel else None
        v = self.vision.pas(t, self.x, self.d, self.tourelle, theta_vrai, e["phi"], cam_reelle)
        if v:
            self.vision_mesures["t"].append(t); self.vision_mesures["latence_ms"].append(v["latence_ms"]); self.vision_mesures["lieu"].append(self.vision.lieu)
            if v["vu"]:
                if abs(v["erreur_pan"]) > 2.0 or abs(v["erreur_tilt"]) > 2.0:      # zone morte : pas de tremblement des servos
                    self.tourelle.commander(self.tourelle.pan + 0.7 * v["erreur_pan"], self.tourelle.tilt + 0.7 * v["erreur_tilt"])
                self.h_camera.append((v["t_image"], v["theta_camera"]))
                # même instant pour l'IMU : on retrouve l'angle IMU à l'instant de la prise de vue
                recule = int(round((t - v["t_image"]) * FE))
                if ch.pret and recule < len(self.h_theta_imu) and abs(v["erreur_pan"]) < 12:
                    imu = self.h_theta_imu[-1 - recule]
                    self.angles["t"].append(v["t_image"]); self.angles["imu"].append(imu); self.angles["camera"].append(v["theta_camera"])
                    self.angles["vrai"].append(theta_vrai if not self.reel else float("nan"))
                    self.amp_cam = max(self.amp_cam, v["theta_camera"])
        patient_vu = (t - self.vision.t_dernier_vu) < 1.0
        if not patient_vu and t > 2.0:
            self.tourelle.commander(0.0, self.tourelle.consigne_tilt)             # patient perdu : retour au centre
        avant = self.securite[0]
        self.securite = R.etat_securite(self.distance_mesuree, patient_vu or t < 2.0)
        self.tourelle.gelee = self.securite[0] == "TROP_PRES"
        if self.securite[0] != avant:
            self.noter(("SÉCURITÉ : " if self.securite[0] != "OK" else "") + self.securite[1])
        self.tourelle.pas(DT)
        # ---- courbes
        self.h_theta_imu.append(ch.theta)
        self.h["t"].append(t); self.h["vrai"].append(e["theta"]); self.h["imu"].append(ch.theta if ch.pret and self.imu_branche else None)
        self.h["repos"].append(ch.repos); self.h["etat"].append(ch.etat); self.h["brut"].append(e["brut"] if self.imu_branche else None)
        self.h["classe_vraie"].append(e["classe"])

    def _verdict(self, verdict, ch, t):
        "Une répétition vient d'être jugée : LED, bip, compteur, mesure de latence."
        classe, conf = verdict
        suspendu = self.securite[0] == "TROP_PRES"
        t_action = t + self.t_calcul[self.mode]           # la carte met quelques millisecondes à calculer
        latence = None; self.en_attente_de_fin = None
        if self.reel:
            latence = 1000 * self.t_calcul[self.mode]
        elif self.haut_vrai:                              # le verdict arrive AVANT la fin vraie du geste : on complètera
            self.en_attente_de_fin = (len(self.mesures["t"]), t_action)
        elif self.t_retour_vrai is not None and t - self.t_retour_vrai < 4.0:
            latence = 1000 * (t_action - self.t_retour_vrai)
        self.t_retour_vrai = None
        vrai = self.classe_geste if self.classe_geste is not None else -1
        verifie = self.securite[0] == "OK"
        self.verdict = dict(t=t, classe=classe, conf=conf, A=ch.A, T=ch.T, r=ch.r, e_mj=ch.e_mj, latence=latence, suspendu=suspendu,
                            verifie=verifie, amp_camera=self.amp_cam - ch.repos)
        self.amp_cam = 0.0; self.classe_geste = None
        if suspendu:
            self.suspendus += 1; self.noter(f"geste ignoré (analyse suspendue) : {CLASSES[classe]}"); return
        self.compteur[classe] = self.compteur.get(classe, 0) + 1
        m = self.mesures
        for cle, val in (("t", t), ("latence_ms", latence if latence is not None else float("nan")), ("mode", self.mode), ("classe", classe),
                         ("vrai", vrai), ("conf", conf), ("A", ch.A), ("T", ch.T), ("r", ch.r), ("e_mj", ch.e_mj), ("verifie", verifie)):
            m[cle].append(val)
        texte = f"{CLASSES[classe]:22s} A={ch.A:3.0f}° T={ch.T:4.2f} s r={ch.r:4.2f} e_mj={ch.e_mj:5.3f}"
        if latence is not None and not self.reel:
            texte += f"  ({latence:+.0f} ms après la fin vraie du geste)"
        if not verifie:
            texte += "  (non vérifié par la caméra)"
        self.noter(texte)

        def agir():                                       # règles du cahier
            if classe == CORRECTE:
                self.led = COULEUR_LED[CORRECTE]; self.t_led = self.t + 1.0; self.bip_jusqua = self.t + 0.15; self.bips += 1
            elif classe in (AMPLITUDE, RAPIDE):
                self.led = COULEUR_LED[classe]; self.t_led = self.t + 1.0
        self.actions.append((t_action, agir))

    # ---- bilan de séance ---------------------------------------------------------------------------------------------
    def bilan(self, bien_etre=None):
        m = self.mesures; c = np.array(m["classe"], int); v = np.array(m["vrai"], int)
        connus = v >= 0
        a_imu, a_cam = np.array(self.angles["imu"]), np.array(self.angles["camera"])
        b = dict(duree_s=round(self.t, 1), mode_final=self.mode, version_modele=open(os.path.join(ARDUINO, "model.h"), encoding="utf-8").read().split('MODELE_VERSION "')[1][:8],
                 repetitions_correctes=int(self.compteur[CORRECTE]), a_corriger_amplitude=int(self.compteur[AMPLITUDE]),
                 a_corriger_vitesse=int(self.compteur[RAPIDE]), autres_mouvements=int(self.compteur[AUTRE]), gestes_ignores_securite=self.suspendus,
                 bips=self.bips, amplitude_moyenne_deg=float(np.mean([a for a, k in zip(m["A"], c) if k in (0, 1, 2)])) if np.any(c <= 2) else None,
                 duree_montee_moyenne_s=float(np.mean([x for x, k in zip(m["T"], c) if k in (0, 1, 2)])) if np.any(c <= 2) else None,
                 bien_etre=bien_etre or {})
        if connus.any():
            b["verdicts_justes"] = f"{int(np.sum(c[connus] == v[connus]))} / {int(connus.sum())}"
        lat = np.array(m["latence_ms"], float)
        for mode in "CBA":
            choix = (np.array(m["mode"]) == mode) & np.isfinite(lat)
            if choix.any():
                b[f"retard_median_ms_mode_{mode}"] = float(np.median(lat[choix]))
        if len(a_imu) > 20:
            ecart = a_imu - a_cam
            b["angle_imu_moins_camera_deg"] = dict(biais=float(ecart.mean()), limites_accord=[float(ecart.mean() - 1.96 * ecart.std()), float(ecart.mean() + 1.96 * ecart.std())], n=int(len(ecart)))
        return b


# ---------------------------------------------------------------------------------------------------------------
# Scénario de la démonstration automatique (100 s) : cas normaux, cas limites, sécurité
# ---------------------------------------------------------------------------------------------------------------
def scenario_demo():
    g = lambda t, c, ty=None: (t, "geste", c, ty)
    return [(2.5, "note", "1. Gestes normaux, mode C (IA + physique)"),
            g(3, CORRECTE), g(3, CORRECTE), g(3, AMPLITUDE), g(3, RAPIDE), g(3, AUTRE, "torsion"), g(3, AUTRE, "flexion_avant"),
            (37, "note", "2. Le patient se décale : la tourelle le suit"), (37, "deplacer", 0.35, 0.0), (39.3, "deplacer", 0.0, 0.0), g(40, CORRECTE),
            (48, "note", "3. Le patient s'approche trop : sécurité"), (48, "deplacer", -0.3, -0.45), (50.3, "deplacer", 0.0, 0.0), g(51, CORRECTE),
            (60.5, "deplacer", 0.0, 0.45), (62.7, "deplacer", 0.0, 0.0),
            (65, "note", "4. Capteur tourné de 90° autour du bras (mode C)"), (65, "capteur", 90), g(66, CORRECTE), g(66, AMPLITUDE),
            (85, "note", "5. Même capteur tourné, mode B (IA seule, cahier d'origine)"), (85, "mode", "B"), g(86, CORRECTE), g(86, AMPLITUDE),
            (106, "capteur", 0), (106, "mode", "C"), (107, "note", "6. Panne : capteur débranché 3 s"), (108, "imu", False), (111, "imu", True),
            g(113.5, CORRECTE)]


DUREE_DEMO = 125.0

# ---------------------------------------------------------------------------------------------------------------
# Affichage Pygame
# ---------------------------------------------------------------------------------------------------------------
L, H = 1280, 720
FOND, PANNEAU, ENCRE, GRIS, BLEU, ORANGE = (245, 246, 248), (255, 255, 255), (25, 25, 25), (110, 110, 110), (37, 125, 224), (244, 114, 48)


def _texte(surface, police, texte, x, y, couleur=ENCRE):
    surface.blit(police.render(texte, True, couleur), (x, y))


def _dessiner_camera(pg, s, sim, zone, polices):
    "Ce que voit la caméra de la tourelle : le patient, plus grand s'il est proche, décalé si la tourelle ne le vise pas."
    x0, y0, w, h = zone
    vue = pg.Surface((w, h)); vue.fill((228, 230, 226)); pg.draw.rect(vue, (176, 182, 188), (0, int(h * 0.80), w, h))
    px_par_deg = w / CHAMP_CAMERA_DEG
    focale = (w / 2) / math.tan(math.radians(CHAMP_CAMERA_DEG / 2))
    distance = math.hypot(sim.x, sim.d); echelle = focale / distance              # pixels par mètre à la distance du patient
    cap = math.degrees(math.atan2(sim.x, sim.d))
    cx = w / 2 + (cap - sim.tourelle.pan) * px_par_deg
    visee = math.degrees(math.atan2(R.HAUTEUR_POITRINE - R.HAUTEUR_CAMERA, distance))
    cy = h * 0.52 + (sim.tourelle.tilt - visee) * px_par_deg                        # hauteur de la poitrine dans l'image
    m = lambda dx, dy: (int(cx + dx * echelle), int(cy - dy * echelle))            # mètres (par rapport à la poitrine) -> pixels
    corps = (70, 80, 95)
    pg.draw.line(vue, corps, m(0, 0.22), m(0, -0.35), max(3, int(0.20 * echelle)))  # tronc
    pg.draw.circle(vue, corps, m(0, 0.40), max(4, int(0.11 * echelle)))             # tête
    pg.draw.line(vue, corps, m(-0.19, 0.20), m(0.19, 0.20), max(3, int(0.07 * echelle)))
    for cote in (-1, 1):
        pg.draw.line(vue, corps, m(cote * 0.09, -0.35), m(cote * 0.11, -1.2), max(3, int(0.09 * echelle)))   # jambes
    gauche_ecran = 1 if sim.patient.bras_gauche else -1                             # face à la caméra, le bras droit est à gauche
    pg.draw.line(vue, corps, m(-gauche_ecran * 0.19, 0.20), m(-gauche_ecran * 0.22, -0.36), max(3, int(0.06 * echelle)))   # bras au repos
    dernier = sim.h["vrai"][-1] if sim.h["vrai"] and sim.h["vrai"][-1] is not None else sim.decideur.chaine.theta
    th = math.radians(dernier); ep = (gauche_ecran * 0.19, 0.20)
    coude = (ep[0] + gauche_ecran * 0.30 * math.sin(th), ep[1] - 0.30 * math.cos(th))
    main = (coude[0] + gauche_ecran * 0.27 * math.sin(th), coude[1] - 0.27 * math.cos(th))
    pg.draw.line(vue, (40, 110, 200), m(*ep), m(*coude), max(3, int(0.06 * echelle)))
    pg.draw.line(vue, (40, 110, 200), m(*coude), m(*main), max(3, int(0.055 * echelle)))
    capteur = m(coude[0] + gauche_ecran * 0.14 * math.sin(th), coude[1] - 0.14 * math.cos(th))
    pg.draw.rect(vue, (220, 40, 40) if not sim.imu_branche else (250, 200, 0), (capteur[0] - 6, capteur[1] - 6, 12, 12))
    for p in (m(*ep), m(*coude), m(*main)):
        pg.draw.circle(vue, (255, 255, 255), p, 4); pg.draw.circle(vue, (0, 150, 120), p, 4, 1)
    pg.draw.line(vue, (255, 255, 255), (w // 2 - 10, h // 2), (w // 2 + 10, h // 2), 1); pg.draw.line(vue, (255, 255, 255), (w // 2, h // 2 - 10), (w // 2, h // 2 + 10), 1)
    s.blit(vue, (x0, y0)); pg.draw.rect(s, GRIS, zone, 1)
    r = sim.vision.resultat
    bandeau = pg.Surface((w - 2, 42), pg.SRCALPHA); bandeau.fill((255, 255, 255, 215)); s.blit(bandeau, (x0 + 1, y0 + 1))
    _texte(s, polices[0], f"Caméra de la tourelle — pose calculée en {sim.vision.lieu.upper()}", x0 + 6, y0 + 4)
    if r:
        _texte(s, polices[1], f"latence {r['latence_ms']:.0f} ms | angle caméra {r['theta_camera']:.0f}°" if r["vu"] else "patient non vu", x0 + 6, y0 + 24, GRIS)


def _dessiner_webcam(pg, s, sim, zone, polices):
    "Mode test réel : l'image de la webcam avec les points de la pose."
    import cv2
    x0, y0, w, h = zone
    with sim.patient.verrou:
        image = None if sim.patient.image is None else sim.patient.image.copy(); points = sim.patient.points
    if image is None:
        pg.draw.rect(s, (30, 30, 30), zone); _texte(s, polices[0], "Webcam : en attente d'une image...", x0 + 10, y0 + 10, (255, 255, 255)); return
    image = cv2.cvtColor(cv2.resize(image, (w, h)), cv2.COLOR_BGR2RGB)
    s.blit(pg.image.frombuffer(image.tobytes(), (w, h), "RGB"), (x0, y0))
    if points:
        ids = (12, 14, 16) if sim.patient.bras == "droit" else (11, 13, 15)
        pts = [(x0 + int(points[i][0] * w), y0 + int(points[i][1] * h)) for i in ids]
        pg.draw.lines(s, (40, 110, 200), False, pts, 4)
        for p in pts:
            pg.draw.circle(s, (255, 255, 255), p, 5)
    _texte(s, polices[0], f"Webcam (test réel) — pose {sim.patient.latence_pose_ms:.0f} ms, {sim.patient.images_par_s:.0f} images/s", x0 + 6, y0 + 4, (255, 255, 0))


def _dessiner_dessus(pg, s, sim, zone, polices):
    "Vue de dessus : le robot, le champ de la caméra, le cône de l'ultrason, le patient, les distances limites."
    x0, y0, w, h = zone
    pg.draw.rect(s, PANNEAU, zone); pg.draw.rect(s, GRIS, zone, 1)
    ox, oy, ech = x0 + w // 2, y0 + h - 16, (h - 40) / 3.3
    for dist, coul in ((DISTANCE_MIN, (230, 120, 120)), (DISTANCE_CIBLE, (120, 190, 120)), (DISTANCE_MAX, (230, 120, 120))):
        pg.draw.arc(s, coul, (ox - dist * ech, oy - dist * ech, 2 * dist * ech, 2 * dist * ech), math.radians(25), math.radians(155), 2)
        _texte(s, polices[1], f"{dist:.1f} m", ox + int(dist * ech * 0.92), oy - int(dist * ech * 0.40) - 6, GRIS)
    pan = math.radians(sim.tourelle.pan)
    for demi, coul in ((CHAMP_CAMERA_DEG / 2, (205, 215, 230)), (R.Ultrason.DEMI_CONE, (250, 190, 150))):
        for signe in (-1, 1):
            a = pan + signe * math.radians(demi)
            pg.draw.line(s, coul, (ox, oy), (ox + int(3.2 * ech * math.sin(a)), oy - int(3.2 * ech * math.cos(a))), 2)
    pg.draw.rect(s, (60, 60, 60), (ox - 9, oy - 6, 18, 12))
    pg.draw.line(s, ORANGE, (ox, oy), (ox + int(22 * math.sin(pan)), oy - int(22 * math.cos(pan))), 4)
    coul = (200, 40, 40) if sim.securite[0] == "TROP_PRES" else ((230, 150, 0) if sim.securite[0] != "OK" else (40, 110, 200))
    pg.draw.circle(s, coul, (ox + int(sim.x * ech), oy - int(sim.d * ech)), 9)
    _texte(s, polices[0], "Vue de dessus : tourelle, caméra, ultrason", x0 + 6, y0 + 4)
    dm = sim.distance_mesuree
    _texte(s, polices[1], f"ultrason {dm:.2f} m (vraie {math.hypot(sim.x, sim.d):.2f} m) | pan {sim.tourelle.pan:+.0f}° tilt {sim.tourelle.tilt:+.0f}°"
           if dm else "ultrason : pas d'écho", x0 + 6, y0 + 22, GRIS)
    _texte(s, polices[1], sim.securite[1], x0 + 6, y0 + 38, (200, 40, 40) if sim.securite[0] == "TROP_PRES" else ((190, 110, 0) if sim.securite[0] != "OK" else (40, 140, 70)))


def _courbe(pg, s, zone, temps, valeurs, t_fin, vmin, vmax, couleur, epaisseur=2):
    x0, y0, w, h = zone; pts = []
    for t, v in zip(temps, valeurs):
        if v is None:
            if len(pts) > 1: pg.draw.lines(s, couleur, False, pts, epaisseur)
            pts = []; continue
        pts.append((x0 + w - (t_fin - t) / 12.0 * w, y0 + h - (min(max(v, vmin), vmax) - vmin) / (vmax - vmin) * h))
    if len(pts) > 1:
        pg.draw.lines(s, couleur, False, pts, epaisseur)


def _dessiner_courbes(pg, s, sim, zone, polices):
    x0, y0, w, h = zone
    pg.draw.rect(s, PANNEAU, zone); pg.draw.rect(s, GRIS, zone, 1)
    t_fin = sim.t; ht = list(sim.h["t"])
    # bandeau des fenêtres : la classe décidée par l'Arduino pour chacune (une par seconde)
    bande = (x0 + 46, y0 + 22, w - 56, 12)
    for t, c, conf in sim.h_fenetres:
        xa = bande[0] + bande[2] - (t_fin - t + 1.0) / 12.0 * bande[2]
        if xa + bande[2] / 12 > bande[0]:
            pg.draw.rect(s, COULEURS[CLASSES[c]], (max(xa, bande[0]), bande[1], bande[2] / 12 - 2, bande[3]))
    _texte(s, polices[1], "fenêtres", x0 + 4, y0 + 20, GRIS)
    xl = x0 + 432                                           # légende : couleur de la classe décidée pour chaque fenêtre de 2 s
    for nom, court in (("CORRECTE", "correcte"), ("AMPLITUDE_INSUFFISANTE", "amplitude"), ("TROP_RAPIDE", "rapide"), ("REPOS", "repos"), ("AUTRE", "autre")):
        pg.draw.rect(s, COULEURS[nom], (xl, y0 + 7, 9, 9)); _texte(s, polices[1], court, xl + 12, y0 + 4, GRIS); xl += 14 + polices[1].size(court)[0] + 8
    # angle du bras
    za = (x0 + 46, y0 + 40, w - 56, int(h * 0.42))
    for v in (0, 45, 90, 135):
        y = za[1] + za[3] - v / 150 * za[3]; pg.draw.line(s, (232, 232, 232), (za[0], y), (za[0] + za[2], y), 1); _texte(s, polices[1], f"{v}°", x0 + 14, y - 7, GRIS)
    seuil = sim.modele["seuils"]["a_min"] + (sim.h["repos"][-1] if sim.h["repos"] else 0)
    y = za[1] + za[3] - seuil / 150 * za[3]; pg.draw.line(s, (240, 190, 120), (za[0], y), (za[0] + za[2], y), 1)
    _texte(s, polices[1], "A_min", za[0] + za[2] - 40, y - 14, (190, 110, 0))
    _courbe(pg, s, za, ht, sim.h["vrai"], t_fin, 0, 150, (150, 150, 150), 5)
    _courbe(pg, s, za, ht, sim.h["imu"], t_fin, 0, 150, BLEU, 2)
    for t, v in sim.h_camera:
        if t_fin - t < 12:
            pg.draw.circle(s, ORANGE, (int(za[0] + za[2] - (t_fin - t) / 12 * za[2]), int(za[1] + za[3] - min(max(v, 0), 150) / 150 * za[3])), 2)
    _texte(s, polices[0], "Angle du bras : ", x0 + 6, y0 + 3)
    _texte(s, polices[0], "vrai", x0 + 130, y0 + 3, (120, 120, 120)); _texte(s, polices[0], "IMU (Arduino)", x0 + 172, y0 + 3, BLEU)
    _texte(s, polices[0], "caméra (Raspberry)", x0 + 292, y0 + 3, ORANGE)
    # accéléromètre et gyroscope bruts
    brut = list(sim.h["brut"])
    for j, (nom, cols, ech, unite) in enumerate((("Accéléromètre (g)", (0, 1, 2), ACC_LSB_PAR_G, 2.0), ("Gyroscope (°/s)", (3, 4, 5), GYR_LSB_PAR_DPS, 200.0))):
        zb = (x0 + 46, za[1] + za[3] + 24 + j * int(h * 0.235), w - 56, int(h * 0.235) - 22)
        pg.draw.line(s, (232, 232, 232), (zb[0], zb[1] + zb[3] / 2), (zb[0] + zb[2], zb[1] + zb[3] / 2), 1)
        for i, coul in zip(cols, (BLEU, ORANGE, (0, 184, 148))):
            _courbe(pg, s, zb, ht, [None if b is None else b[i] / ech for b in brut], t_fin, -unite, unite, coul, 1)
        _texte(s, polices[1], nom + "  x y z", zb[0] + 4, zb[1] - 16, GRIS)
        _texte(s, polices[1], f"±{unite:g}", x0 + 4, zb[1] + zb[3] / 2 - 7, GRIS)


def _dessiner_tableau(pg, s, sim, zone, polices):
    "LED, buzzer, verdict, compteurs, mesures, journal."
    x0, y0, w, h = zone
    pg.draw.rect(s, PANNEAU, zone); pg.draw.rect(s, GRIS, zone, 1)
    clignote = sim.capteur_perdu and int(sim.t * 4) % 2 == 0
    pg.draw.circle(s, (90, 20, 20) if clignote else sim.led, (x0 + 46, y0 + 48), 30); pg.draw.circle(s, (40, 40, 40), (x0 + 46, y0 + 48), 30, 2)
    _texte(s, polices[1], "LED RGB", x0 + 22, y0 + 84, GRIS)
    bip = sim.bip_jusqua > sim.t
    pg.draw.polygon(s, (255, 200, 0) if bip else (200, 200, 200), [(x0 + 100, y0 + 38), (x0 + 112, y0 + 38), (x0 + 126, y0 + 26), (x0 + 126, y0 + 70), (x0 + 112, y0 + 58), (x0 + 100, y0 + 58)])
    _texte(s, polices[1], "BIP" if bip else "buzzer", x0 + 96, y0 + 84, ENCRE if bip else GRIS)
    ch = sim.decideur.chaine
    etat = "CAPTEUR PERDU" if sim.capteur_perdu else ("CALIBRATION" if not ch.pret else ["REPOS", "MONTÉE", "DESCENTE"][ch.etat])
    _texte(s, polices[2], f"Mode {sim.mode}", x0 + 150, y0 + 8)
    _texte(s, polices[0], {"C": "IA + physique", "B": "IA seule (fenêtres)", "A": "règles seules"}[sim.mode], x0 + 236, y0 + 14, GRIS)
    _texte(s, polices[0], f"Machine à états : {etat}", x0 + 150, y0 + 40)
    v = sim.verdict
    if v and sim.t - v["t"] < 6:
        _texte(s, polices[2], CLASSES[v["classe"]].replace("_", " ") + ("  (ignoré : sécurité)" if v["suspendu"] else ""), x0 + 150, y0 + 62, COULEURS[CLASSES[v["classe"]]])
        ligne = f"A = {v['A']:.0f}°   T = {v['T']:.2f} s   r = {v['r']:.2f}   e_mj = {v['e_mj']:.3f}   confiance {v['conf']:.2f}"
        _texte(s, polices[0], ligne, x0 + 150, y0 + 92)
        if v["latence"] is not None:
            _texte(s, polices[0], f"retard du retour : {v['latence']:+.0f} ms après la fin du geste" if not sim.reel else f"calcul de la carte : {v['latence']:.1f} ms", x0 + 150, y0 + 112, GRIS)
    c = sim.compteur
    _texte(s, polices[2], f"{c[CORRECTE]}", x0 + 16, y0 + 112, COULEURS["CORRECTE"]); _texte(s, polices[1], "correctes", x0 + 46, y0 + 122, GRIS)
    _texte(s, polices[2], f"{c[AMPLITUDE] + c[RAPIDE]}", x0 + 16, y0 + 140, COULEURS["AMPLITUDE_INSUFFISANTE"]); _texte(s, polices[1], "à corriger", x0 + 46, y0 + 150, GRIS)
    _texte(s, polices[1], f"autres mouvements : {c[AUTRE]}", x0 + 150, y0 + 136, GRIS)
    seuils = sim.modele["seuils"]
    _texte(s, polices[1], f"seuils physiques : A_min {seuils['a_min']:.0f}°, T_min {seuils['t_min']:.2f} s | calcul carte {1000*sim.t_calcul[sim.mode]:.1f} ms (ATmega328P simulé)", x0 + 150, y0 + 152, GRIS)
    pg.draw.line(s, (220, 220, 220), (x0 + 8, y0 + 174), (x0 + w - 8, y0 + 174), 1)
    for i, ligne in enumerate(sim.journal[-((h - 184) // 17):]):
        _texte(s, polices[1], ligne[:118], x0 + 10, y0 + 180 + i * 17, (200, 40, 40) if "SÉCURITÉ" in ligne else ENCRE)


AIDE = "1 correcte  2 amplitude insuffisante  3 trop rapide  4 autre mouvement  A série  |  M mode C/B/A  D tourner capteur  N bruit  G bras  I débrancher  F Edge/Fog  |  flèches : déplacer le patient  |  P pause  ÉCHAP fin"


def dessiner(pg, s, sim, polices):
    s.fill(FOND)
    zone_cam = (10, 10, 500, 400)
    (_dessiner_webcam if sim.reel else _dessiner_camera)(pg, s, sim, zone_cam, polices)
    _dessiner_dessus(pg, s, sim, (10, 420, 500, 270), polices)
    _dessiner_tableau(pg, s, sim, (520, 10, 750, 300), polices)
    _dessiner_courbes(pg, s, sim, (520, 320, 750, 370), polices)
    _texte(s, polices[1], AIDE if not sim.reel else "TEST RÉEL : levez le bras sur le côté, face à la webcam  |  M mode  F Edge/Fog  P pause  ÉCHAP fin", 10, 698, GRIS)


def simulateur(duree_max=None, scenario=None, webcam=None, bras="droit", mode="C", sans_ecran=False, capture=None, temps_reel=True, graine=2, questions=True):
    """Lance le simulateur. Renvoie (journal, mesures, bilan, simulation).
    scenario : liste d'actions horodatées (voir scenario_demo) ; webcam : numéro de caméra ou chemin d'une vidéo (test réel) ;
    sans_ecran : pas de fenêtre (serveur, tests) ; capture : dossier où enregistrer les images (vidéo de secours) ;
    temps_reel=False : le temps simulé avance aussi vite que possible (reproductible, utile pour enregistrer)."""
    if sans_ecran:
        os.environ["SDL_VIDEODRIVER"] = "dummy"; os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame as pg
    patient = PA.PatientWebcam(webcam, bras) if webcam is not None else None
    sim = Simulation(patient, mode, graine, scenario)
    pg.init()
    fenetre = pg.display.set_mode((L, H)); pg.display.set_caption("MoveWise Coach — simulateur temps réel")
    polices = [pg.font.SysFont("dejavusans,arial", 15), pg.font.SysFont("dejavusans,arial", 12), pg.font.SysFont("dejavusans,arial", 22, bold=True)]
    son = None
    try:                                                   # un vrai bip dans les haut-parleurs, si le son est disponible
        pg.mixer.init(22050, -16, 1)
        onde = (np.sin(2 * np.pi * 880 * np.arange(int(0.15 * 22050)) / 22050) * 12000).astype(np.int16)
        son = pg.mixer.Sound(buffer=onde.tobytes())
    except Exception:
        son = None
    horloge = pg.time.Clock(); debut = time.perf_counter(); bips_joues = 0; n_image = 0; fin = False; cible_simulee = 0.0
    touches = {pg.K_1: CORRECTE, pg.K_2: AMPLITUDE, pg.K_3: RAPIDE, pg.K_4: AUTRE, pg.K_KP1: CORRECTE, pg.K_KP2: AMPLITUDE, pg.K_KP3: RAPIDE, pg.K_KP4: AUTRE}
    if capture:
        os.makedirs(capture, exist_ok=True)
    try:
        while not fin:
            for ev in pg.event.get():
                if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE):
                    fin = True
                elif ev.type == pg.KEYDOWN:
                    if ev.key in touches: sim.geste(touches[ev.key])
                    elif ev.key == pg.K_a:
                        for c in (CORRECTE, CORRECTE, AMPLITUDE, CORRECTE, RAPIDE, CORRECTE, AUTRE, AMPLITUDE, CORRECTE, RAPIDE): sim.geste(c)
                    elif ev.key == pg.K_m: sim.changer_mode()
                    elif ev.key == pg.K_d and not sim.reel: sim.tourner_capteur()
                    elif ev.key == pg.K_n: sim.regler_bruit()
                    elif ev.key == pg.K_i: sim.brancher_imu()
                    elif ev.key == pg.K_f: sim.changer_lieu()
                    elif ev.key == pg.K_g and not sim.reel:
                        sim.patient.bras_gauche = not sim.patient.bras_gauche; sim.noter("Capteur sur le bras " + ("gauche" if sim.patient.bras_gauche else "droit"))
                    elif ev.key == pg.K_p: sim.pause = not sim.pause
            if not sim.scenario or sim.i_scenario >= len(sim.scenario):
                k = pg.key.get_pressed()                   # flèches maintenues : le patient se déplace
                if not any(a[1] == "deplacer" for a in sim.scenario):
                    sim.vx = 0.5 * (k[pg.K_RIGHT] - k[pg.K_LEFT]); sim.vd = 0.5 * (k[pg.K_UP] - k[pg.K_DOWN])
            # le temps : réel (l'horloge du PC) ou simulé (une image = 1/30 s)
            cible_simulee += 1.0 / 30
            cible = (time.perf_counter() - debut) if temps_reel else cible_simulee
            pas = 0
            while sim.t + DT <= cible and pas < 25 and not sim.pause:
                sim.tic(); pas += 1
            if sim.pause:
                debut = time.perf_counter() - sim.t
            if son and sim.bips > bips_joues:
                son.play(); bips_joues = sim.bips
            dessiner(pg, fenetre, sim, polices)
            pg.display.flip(); n_image += 1
            if capture:
                pg.image.save(fenetre, os.path.join(capture, f"image_{n_image:05d}.jpg"))
            if temps_reel:
                horloge.tick(30)
            if duree_max and sim.t >= duree_max:
                fin = True
        bien_etre = {}
        if questions and not sans_ecran:                   # fin de séance : 3 questions de bien-être (cahier, scénario d'usage)
            for cle, question in (("douleur", "Douleur pendant l'exercice ?"), ("fatigue", "Fatigue ?"), ("moral", "Moral aujourd'hui ?")):
                reponse = None
                while reponse is None:
                    fenetre.fill(FOND); _texte(fenetre, polices[2], "Fin de séance — " + question, 80, 250)
                    _texte(fenetre, polices[0], "Répondez avec les touches 1 (très peu / très bas) à 5 (beaucoup / très bon). ÉCHAP : passer.", 80, 300, GRIS)
                    pg.display.flip()
                    for ev in pg.event.get():
                        if ev.type == pg.KEYDOWN:
                            if ev.key == pg.K_ESCAPE: reponse = 0
                            elif pg.K_1 <= ev.key <= pg.K_5: reponse = ev.key - pg.K_0
                            elif pg.K_KP1 <= ev.key <= pg.K_KP5: reponse = ev.key - pg.K_KP1 + 1
                    horloge.tick(30)
                bien_etre[cle] = reponse or None
    finally:
        if patient is not None:
            patient.fermer()
        pg.quit()
    bilan = sim.bilan(bien_etre)
    return sim.journal, sim.mesures, bilan, sim
