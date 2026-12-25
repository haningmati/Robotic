"""Le patient du simulateur : virtuel (gestes réels rejoués à la demande) ou réel (votre bras devant la webcam).

Dans les deux cas, la méthode echantillon() renvoie toutes les 20 ms ce que lirait l'Arduino sur le MPU-6050,
plus la vérité (angle vrai du bras) quand elle est connue.
"""
import os, time, threading, collections
import numpy as np
from scipy.signal import butter, filtfilt
from . import donnees as D, physique as P
from .config import FE, REPOS, AUTRE, CLASSES, DONNEES

MIROIR = np.array([1, -1, 1, -1, 1, -1])           # même montage sur le bras gauche : le geste est vu dans un miroir


class PatientVirtuel:
    "Une personne du jeu de données (gestes réels REHAB24-6) qui exécute les gestes qu'on lui demande."

    def __init__(self, identifiant=8, graine=1, source="rehab"):
        self.rng = np.random.default_rng(graine)
        personnes = D.creer_jeu(source, 0, series_par_classe=0)[0]
        self.personne = next(p for p in personnes if p["id"] == identifiant)
        self.montage = dict(self.personne["montage"])
        self.file = collections.deque()             # gestes demandés, pas encore commencés
        self.bras_gauche = False
        self.evenement = None                       # description du geste en cours (classe vraie, amplitude, durée)
        self.historique = []                        # gestes exécutés : (instant de fin, classe, amplitude, durée de montée)
        self.t = 0.0; self.attente = 0
        self.maj_montage()

    def maj_montage(self):
        "Prépare une minute de repos naturel (petits balancements) avec le montage actuel du capteur."
        self.repos_long = D.creer_flux(self.personne, [-60.0], self.rng, self.montage, repos_initial=0.1)
        ecart = self.repos_long["theta"] - np.degrees(self.personne["repos"])
        # instants où le bras repasse exactement par sa position de repos : c'est là qu'on raccorde les gestes, sans saut
        self.passages = np.flatnonzero(np.diff(np.sign(ecart)) != 0)
        self.passages = self.passages[(self.passages > 20) & (self.passages < len(ecart) - 20)]
        self.morceau, self.i, self.evenement = self.repos_long, int(self.passages[0]), None

    def demander(self, classe, type_autre=None):
        "Ajoute un geste à faire (classe du cahier ; pour AUTRE, type_autre choisit le mouvement)."
        self.file.append((classe, type_autre))

    def occupe(self):
        return bool(self.file) or (self.evenement is not None)

    def echantillon(self):
        "Une mesure toutes les 20 ms : brut (6 entiers), angle vrai, azimut, classe vraie de l'instant."
        au_repos = self.morceau is self.repos_long
        if au_repos:
            if self.i >= self.passages[-1]:                                   # fin de la minute de repos : on reboucle
                self.i = int(self.passages[0])
            self.attente += 1
            if self.file and self.t > 1.6 and (self.i in self.passages or self.attente > 60):   # un geste est demandé
                classe, type_autre = self.file.popleft()
                item = (AUTRE, type_autre) if classe == AUTRE else classe
                self.morceau = D.creer_flux(self.personne, [item], self.rng, self.montage, repos_initial=0.1, pause=0.3, bords_calmes=True)
                self.i = 0; self.evenement = self.morceau["evenements"][0]
        elif self.i >= len(self.morceau["brut"]):                             # geste terminé : retour au repos
            e = self.evenement; self.historique.append((self.t, e["classe"], e["amplitude"], e["duree_montee"]))
            self.morceau, self.evenement, self.attente = self.repos_long, None, 0
            self.i = int(self.rng.choice(self.passages))
        f, i = self.morceau, self.i; self.i += 1; self.t += 1.0 / FE
        brut = f["brut"][i].astype(np.int32)
        if self.bras_gauche:
            brut = brut * MIROIR
        return dict(brut=brut.tolist(), theta=float(f["theta"][i]), phi=float(f["phi"][i]), theta_bras=float(f["theta_bras"][i]),
                    classe=int(f["etiquette"][i]), reel=False)


# ---------------------------------------------------------------------------------------------------------------
# Le vrai bras devant la webcam : MediaPipe Pose -> direction du bras -> capteur virtuel
# ---------------------------------------------------------------------------------------------------------------
def angles_depuis_pose(monde, bras="droit"):
    """Élévation et azimut de l'avant-bras et du bras à partir des points 3D de MediaPipe (repère : x vers la droite de
    l'image, y vers le bas, z vers la caméra négatif). Renvoie (theta_f, phi_f, theta_u, phi_u) en radians."""
    epaule, coude, poignet = (12, 14, 16) if bras == "droit" else (11, 13, 15)
    cote = -1.0 if bras == "droit" else 1.0         # face à la caméra, le bras droit est à gauche dans l'image

    def segment(a, b):
        v = np.asarray(monde[b], float) - np.asarray(monde[a], float)
        d = np.array([-v[2], -v[1], cote * v[0]])   # notre repère : X vers la caméra, Y vers le haut, Z sur le côté du bras
        d /= np.linalg.norm(d) + 1e-9
        return P.angles(d)
    tf, pf = segment(coude, poignet); tu, pu = segment(epaule, coude)
    return float(tf), float(pf), float(tu), float(pu)


def angle_image(points, bras="droit"):
    "Angle du bras mesuré dans l'image (2D), comme le ferait la caméra du Raspberry : épaule -> poignet, depuis la verticale."
    epaule, poignet = (12, 16) if bras == "droit" else (11, 15)
    v = np.asarray(points[poignet][:2], float) - np.asarray(points[epaule][:2], float)
    return float(np.degrees(np.arctan2(abs(v[0]), v[1])))      # y de l'image vers le bas : 0° = bras pendant


def creer_detecteur_pose():
    "Détecteur MediaPipe Pose, ancienne ou nouvelle interface. Renvoie detecter(image RGB) -> (points image, points 3D) ou None."
    import mediapipe as mp
    if hasattr(mp, "solutions"):                    # anciennes versions de MediaPipe
        pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0, min_detection_confidence=0.5)

        def detecter(rgb):
            r = pose.process(rgb)
            if not r.pose_landmarks or not r.pose_world_landmarks:
                return None
            return ([(l.x, l.y, l.visibility) for l in r.pose_landmarks.landmark], [(l.x, l.y, l.z) for l in r.pose_world_landmarks.landmark])
        return detecter
    from mediapipe.tasks import python as taches   # versions récentes : le modèle est un fichier .task à télécharger une fois
    from mediapipe.tasks.python import vision
    modele = os.path.join(DONNEES, "pose_landmarker_lite.task")
    if not os.path.exists(modele):
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        print("Téléchargement du modèle de pose (5,8 Mo, une seule fois)...")
        urllib.request.urlretrieve(url, modele)
    options = vision.PoseLandmarkerOptions(base_options=taches.BaseOptions(model_asset_path=modele), running_mode=vision.RunningMode.IMAGE, num_poses=1)
    detecteur = vision.PoseLandmarker.create_from_options(options)

    def detecter(rgb):
        r = detecteur.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not r.pose_landmarks or not r.pose_world_landmarks:
            return None
        return ([(l.x, l.y, l.visibility) for l in r.pose_landmarks[0]], [(l.x, l.y, l.z) for l in r.pose_world_landmarks[0]])
    return detecter


class PatientWebcam:
    """Votre bras, filmé par la webcam (ou une vidéo) : la pose donne la direction du bras, le capteur virtuel en déduit
    ce que mesurerait un MPU-6050 sur votre avant-bras. Le capteur virtuel a 0,35 s de retard : il faut lisser la pose
    avant de la dériver deux fois (une accélération calculée sur une pose bruitée serait inutilisable)."""
    RETARD = 0.35

    def __init__(self, source=0, bras="droit", graine=1):
        import cv2
        self.cv2 = cv2; self.bras = bras; self.rng = np.random.default_rng(graine)
        self.capture = cv2.VideoCapture(source, cv2.CAP_DSHOW) if (os.name == "nt" and isinstance(source, int)) else cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise RuntimeError("Webcam ou vidéo introuvable")
        self.detecter = creer_detecteur_pose()
        self.montage = P.montage_par_defaut(); self.bras_gauche = (bras == "gauche")
        self.tampon = collections.deque(maxlen=120)  # (instant, theta_f, phi_f, theta_u, phi_u) des 4 dernières secondes
        self.image = None; self.points = None; self.theta_image = None
        self.latence_pose_ms = 0.0; self.images_par_s = 0.0; self.vu = False
        self.verrou = threading.Lock(); self.actif = True; self.historique = []
        self.fil = threading.Thread(target=self._boucle, daemon=True); self.fil.start()

    def _boucle(self):
        "Fil d'exécution séparé : lit les images et calcule la pose, sans ralentir la boucle à 50 Hz du simulateur."
        dernier = time.perf_counter()
        while self.actif:
            ok, bgr = self.capture.read()
            if not ok:
                time.sleep(0.01); continue
            t0 = time.perf_counter()
            resultat = self.detecter(self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB))
            t1 = time.perf_counter()
            with self.verrou:
                self.image = bgr; self.latence_pose_ms = 1000 * (t1 - t0)
                self.images_par_s = 0.9 * self.images_par_s + 0.1 / max(t1 - dernier, 1e-3); dernier = t1
                self.vu = resultat is not None
                if resultat:
                    self.points = resultat[0]; self.theta_image = angle_image(resultat[0], self.bras)
                    self.tampon.append((t0,) + angles_depuis_pose(resultat[1], self.bras))

    def demander(self, *a, **k): pass
    def occupe(self): return False

    def echantillon(self):
        "Mesure du capteur virtuel pour l'instant (maintenant - 0,35 s), calculée sur la pose lissée de la dernière seconde."
        maintenant = time.perf_counter()
        with self.verrou:
            pts = np.array(self.tampon) if len(self.tampon) >= 8 else None
        if pts is None or maintenant - pts[-1, 0] > 0.5 or pts[-1, 0] - pts[0, 0] < 1.2:      # pas (encore) de pose : bras pendant, immobile
            return dict(brut=[-8192, 0, 0, 0, 0, 0], theta=None, phi=0.0, theta_bras=0.0, classe=-1, reel=True)
        t = np.arange(maintenant - 1.2, maintenant, 1.0 / P.FE_INTERNE)
        b, a = butter(2, 3.0 / (P.FE_INTERNE / 2))                                              # un bras ne bouge pas au-delà de 3 Hz
        voies = [filtfilt(b, a, np.interp(t, pts[:, 0], np.unwrap(pts[:, k]) if k in (2, 4) else pts[:, k])) for k in range(1, 5)]
        brut = P.imu_virtuelle(voies[0], voies[1], voies[2], voies[3], np.zeros(len(t)), self.montage, self.rng)
        i = int(round((1.2 - self.RETARD) * FE))
        return dict(brut=brut[i].tolist(), theta=float(np.degrees(voies[0][i * 4])), phi=float(np.degrees(voies[1][i * 4])),
                    theta_bras=float(np.degrees(voies[2][i * 4])), classe=-1, reel=True)

    def fermer(self):
        self.actif = False; self.fil.join(timeout=1.0); self.capture.release()
