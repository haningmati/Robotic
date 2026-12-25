"""La chaîne embarquée, échantillon par échantillon : ce fichier fait en Python EXACTEMENT ce que fait l'Arduino.

Le code C correspondant est arduino/movewise/movewise_core.h : mêmes noms, mêmes calculs, dans le même ordre.
À chaque mesure du MPU-6050 (toutes les 20 ms) :
    1. angle du bras : la gravité et le gyroscope sont fusionnés par un filtre complémentaire ;
    2. machine à états repos / montée / descente avec hystérésis -> amplitude A, durée T, rapport r, écart e_mj ;
    3. statistiques de la fenêtre de 2 s calculées « en flux » (sans garder les 100 échantillons en mémoire) ;
    4. toutes les secondes (fin de fenêtre) : les descripteurs (B) et (C) sont prêts pour le classifieur.
"""
import math
from .config import (DT, FENETRE, PAS, ACC_LSB_PAR_G, GYR_LSB_PAR_DPS, TAU_FILTRE, SEUIL_DEPART_DEG,
                     SEUIL_RETOUR_DEG, SEUIL_PIC_DEG, N_TAMPON)
from .physique import S10, PART_10_90

E_REPOS, E_MONTEE, E_DESCENTE = 0, 1, 2          # états de la machine à états
N_CALIBRATION = 50                               # 1 s immobile au démarrage : biais du gyroscope et direction de la gravité
PRE_HISTORIQUE = 16                              # points gardés avant le déclenchement (0,64 s) : le début du geste est lent
PAS_TAMPON_DEG = 0.75                            # un octet du tampon = 0,75° (0 à 191°)
ALPHA = DT / (TAU_FILTRE + DT)                   # poids de l'accéléromètre dans le filtre complémentaire (0,038)
NOMS_B = [f"{s}_{a}" for a in ("ax", "ay", "az", "gx", "gy", "gz") for s in ("moy", "ect", "min", "max")]
NOMS_C = ["A", "T", "r", "e_mj", "montee_finie", "theta_max_fenetre", "ect_theta", "vitesse_plan", "vitesse_hors_plan",
          "ect_norme_acc"]


class Bloc:
    "Statistiques d'un bloc de 50 échantillons (1 s). Une fenêtre de 2 s = les deux derniers blocs : rien d'autre à stocker."
    __slots__ = ("somme", "carre", "mini", "maxi", "s_theta", "c_theta", "max_theta", "c_vit", "c_hors", "s_norme", "c_norme", "n")

    def __init__(self):
        self.vider()

    def vider(self):
        self.somme = [0] * 6; self.carre = [0] * 6            # entiers exacts (int32 et int64 sur la carte)
        self.mini = [32767] * 6; self.maxi = [-32768] * 6
        self.s_theta = self.c_theta = 0.0; self.max_theta = -1000.0
        self.c_vit = self.c_hors = self.s_norme = self.c_norme = 0.0; self.n = 0


class ChaineArduino:
    def __init__(self):
        self.k = 0                                  # numéro de l'échantillon
        self.biais = [0.0, 0.0, 0.0]                # biais du gyroscope (LSB), mesuré au démarrage
        self.cal_acc = [0.0, 0.0, 0.0]; self.cal_gyr = [0.0, 0.0, 0.0]; self.cal_n = 0
        self.cal_min = [32767] * 3; self.cal_max = [-32768] * 3
        self.pret = False                           # la calibration est-elle finie ?
        self.u = [0.0, 1.0, 0.0]                    # direction « vers le haut » vue par le capteur (vecteur unitaire)
        self.theta = 0.0; self.theta_prec = 0.0     # angle du bras (degrés)
        self.vitesse = 0.0                          # vitesse de l'angle (°/s), lissée
        self.repos = 0.0                            # angle de repos (suivi lentement quand le bras ne bouge pas)
        self.etat = E_REPOS
        self.k_depart = 0; self.theta_max = 0.0; self.k_max = 0; self.vit_max = 0.0
        self.A = self.T = self.r = self.e_mj = 0.0; self.montee_finie = 0
        self.k_fin = -10**9                         # échantillon où la dernière répétition s'est terminée
        self.rep_active = False                     # une répétition est en cours ou vient de finir
        self.tampon = [0] * N_TAMPON; self.n_tampon = 0; self.decimation = 2; self.compteur_dec = 0
        self.k_tampon0 = 0                          # échantillon du premier point du tampon
        self.blocs = [Bloc(), Bloc()]; self.i_bloc = 0; self.blocs_pleins = 0
        self.nb_reps = 0

    # ---- 1. filtre complémentaire -----------------------------------------------------------------------------
    def _filtre(self, ax, ay, az, gx, gy, gz):
        "Met à jour la direction de la gravité u avec le gyroscope (rapide) et l'accéléromètre (lent), renvoie l'angle."
        u = self.u
        # gyroscope : un vecteur fixe dans la pièce tourne en sens inverse dans le repère du capteur : du/dt = -w x u
        px = u[0] - (gy * u[2] - gz * u[1]) * DT
        py = u[1] - (gz * u[0] - gx * u[2]) * DT
        pz = u[2] - (gx * u[1] - gy * u[0]) * DT
        norme = math.sqrt(ax * ax + ay * ay + az * az)             # en g : vaut 1 si le capteur ne fait que peser
        if norme > 0.05:
            # l'accéléromètre ne donne la gravité que si le bras n'accélère pas : on lui fait moins confiance sinon
            a = ALPHA if 0.85 < norme < 1.15 else ALPHA * 0.125
            px += a * (ax / norme - px); py += a * (ay / norme - py); pz += a * (az / norme - pz)
        n = math.sqrt(px * px + py * py + pz * pz)
        u[0], u[1], u[2] = px / n, py / n, pz / n
        c = -u[0]                                                  # cos(theta) = -u_x (au repos, bras pendant : u_x = -1)
        c = 1.0 if c > 1.0 else (-1.0 if c < -1.0 else c)
        return math.degrees(math.acos(c)), norme

    # ---- 2. tampon de la montée ---------------------------------------------------------------------------------
    def _tampon_ajouter(self, theta):
        q = int(theta / PAS_TAMPON_DEG + 0.5); q = 0 if q < 0 else (255 if q > 255 else q)
        if self.etat == E_REPOS:                                   # au repos : on ne garde que les derniers points
            if self.n_tampon == PRE_HISTORIQUE:
                for i in range(PRE_HISTORIQUE - 1):
                    self.tampon[i] = self.tampon[i + 1]
                self.tampon[PRE_HISTORIQUE - 1] = q; self.k_tampon0 += 2
            else:
                if self.n_tampon == 0:
                    self.k_tampon0 = self.k
                self.tampon[self.n_tampon] = q; self.n_tampon += 1
        else:                                                      # pendant la montée : on remplit, puis on dilue par 2
            if self.n_tampon == N_TAMPON:
                for i in range(N_TAMPON // 2):
                    self.tampon[i] = self.tampon[2 * i]
                self.n_tampon = N_TAMPON // 2; self.decimation *= 2
            self.tampon[self.n_tampon] = q; self.n_tampon += 1

    def _indicateurs(self):
        "Fin de montée : amplitude A, durée T (entre 10 % et 90 %), rapport r, écart e_mj au geste lisse."
        self.A = self.theta_max - self.repos
        self.T = self.r = self.e_mj = 0.0
        if self.A < 1.0 or self.n_tampon < 4:
            return
        # les PRE_HISTORIQUE premiers points sont espacés de 2 échantillons, les suivants de `decimation` échantillons...
        # ... sauf si le tampon a été dilué : tous les points sont alors espacés de `decimation` échantillons.
        pas0 = 2 if self.decimation == 2 else self.decimation
        dt = pas0 * DT
        inv = PAS_TAMPON_DEG / self.A; base = self.repos / self.A
        i10 = i90 = -1; i_max = 0; u_max = -10.0
        for i in range(self.n_tampon):
            ui = self.tampon[i] * inv - base
            if i10 < 0 and ui >= 0.10: i10 = i
            if i90 < 0 and ui >= 0.90: i90 = i
            if ui > u_max: u_max = ui; i_max = i
        if i10 < 0 or i90 <= i10:
            return

        def instant(i, niveau):                                    # passage exact par interpolation entre deux points
            if i == 0:
                return 0.0
            u0 = self.tampon[i - 1] * inv - base; u1 = self.tampon[i] * inv - base
            return (i - 1 + ((niveau - u0) / (u1 - u0) if u1 > u0 else 1.0)) * dt

        t10 = instant(i10, 0.10); t90 = instant(i90, 0.90)
        self.T = (t90 - t10) / PART_10_90
        if self.T <= 0.0:
            self.T = 0.0; return
        t0 = t10 - S10 * self.T
        self.r = self.vit_max * self.T / self.A
        somme = 0.0; n = 0
        for i in range(i_max + 1):
            s = (i * dt - t0) / self.T
            if 0.0 <= s <= 1.0:
                e = self.tampon[i] * inv - base - s * s * s * (10.0 + s * (6.0 * s - 15.0))
                somme += e * e; n += 1
        if n >= 3:
            self.e_mj = math.sqrt(somme / n)

    # ---- 3. un échantillon ---------------------------------------------------------------------------------------
    def pas_sans_rotation(self, brut):
        "Le pas proprement dit (même fonction que chaine_pas en C). 'fenetre' vaut True quand une fenêtre se termine."
        sortie = {}
        if not self.pret:                                          # ---- calibration : 1 s sans bouger
            for i in range(3):
                self.cal_acc[i] += brut[i]; self.cal_gyr[i] += brut[3 + i]
                if brut[3 + i] < self.cal_min[i]: self.cal_min[i] = brut[3 + i]
                if brut[3 + i] > self.cal_max[i]: self.cal_max[i] = brut[3 + i]
            self.cal_n += 1
            if self.cal_n == N_CALIBRATION:
                bouge = max(self.cal_max[i] - self.cal_min[i] for i in range(3)) > 12.0 * GYR_LSB_PAR_DPS
                if bouge:                                          # le bras a bougé : on recommence la calibration
                    self.cal_acc = [0.0] * 3; self.cal_gyr = [0.0] * 3; self.cal_n = 0
                    self.cal_min = [32767] * 3; self.cal_max = [-32768] * 3
                else:
                    self.biais = [g / N_CALIBRATION for g in self.cal_gyr]
                    n = math.sqrt(sum(a * a for a in self.cal_acc))
                    self.u = [a / n for a in self.cal_acc]
                    c = max(-1.0, min(1.0, -self.u[0]))
                    self.theta = self.theta_prec = self.repos = math.degrees(math.acos(c))
                    self.pret = True
            self.k += 1
            return sortie
        ax, ay, az = brut[0] / ACC_LSB_PAR_G, brut[1] / ACC_LSB_PAR_G, brut[2] / ACC_LSB_PAR_G             # en g
        k_rad = math.pi / (180.0 * GYR_LSB_PAR_DPS)
        gx, gy, gz = (brut[3] - self.biais[0]) * k_rad, (brut[4] - self.biais[1]) * k_rad, (brut[5] - self.biais[2]) * k_rad
        self.theta, norme = self._filtre(ax, ay, az, gx, gy, gz)
        self.vitesse = 0.6 * self.vitesse + 0.4 * (self.theta - self.theta_prec) / DT                      # °/s
        self.theta_prec = self.theta
        w2 = (gx * gx + gy * gy + gz * gz) * (180.0 / math.pi) ** 2                                         # (°/s)²
        hors2 = w2 - self.vitesse * self.vitesse                   # ce qui tourne sans changer l'angle : torsion, autre plan
        if hors2 < 0.0: hors2 = 0.0
        # ---- machine à états
        ecart = self.theta - self.repos
        if self.etat == E_REPOS:
            if ecart > SEUIL_DEPART_DEG:
                self.etat = E_MONTEE; self.k_depart = self.k; self.theta_max = self.theta; self.k_max = self.k
                self.vit_max = self.vitesse; self.montee_finie = 0; self.rep_active = True
                self.A = ecart; self.T = self.r = self.e_mj = 0.0; self.decimation = 2; self.compteur_dec = 0
            elif ecart < -3.0:                                     # le bras est plus bas que le « repos » : mauvais repos,
                self.repos += ecart * (DT / 0.2)                   # (calibration bras levé, capteur déplacé) on le corrige vite
            elif -4.0 < self.vitesse < 4.0:                        # bras calme : l'angle de repos suit lentement
                self.repos += ecart * (DT / 1.5)
        elif self.etat == E_MONTEE:
            if self.theta > self.theta_max: self.theta_max = self.theta; self.k_max = self.k
            if self.vitesse > self.vit_max: self.vit_max = self.vitesse
            self.A = self.theta_max - self.repos
            self.T = (self.k - self.k_depart) * DT                 # durée écoulée, en attendant la vraie durée
            if self.theta < self.theta_max - SEUIL_PIC_DEG or (self.k - self.k_max) * DT > 0.4:
                self._indicateurs(); self.montee_finie = 1; self.etat = E_DESCENTE; sortie["fin_montee"] = True
        else:                                                      # E_DESCENTE
            if self.theta > self.theta_max: self.theta_max = self.theta; self.A = self.theta_max - self.repos
        if self.etat != E_REPOS:
            if ecart < SEUIL_RETOUR_DEG:                           # retour au repos : la répétition est terminée
                if not self.montee_finie:
                    self._indicateurs(); self.montee_finie = 1
                self.etat = E_REPOS; self.k_fin = self.k; self.nb_reps += 1; sortie["fin_repetition"] = True
                self.n_tampon = 0
            elif (self.k - self.k_depart) * DT > 12.0:             # geste interminable : nouvelle posture de repos
                self.etat = E_REPOS; self.repos = self.theta; self.k_fin = self.k; self.rep_active = False
                self.n_tampon = 0; self.A = self.T = self.r = self.e_mj = 0.0; self.montee_finie = 0
        # ---- tampon de la montée (un point sur `decimation`)
        if self.etat != E_DESCENTE:
            self.compteur_dec += 1
            if self.compteur_dec >= self.decimation:
                self.compteur_dec = 0; self._tampon_ajouter(self.theta)
        # ---- statistiques du bloc en cours
        b = self.blocs[self.i_bloc]
        for i in range(6):
            v = brut[i]; b.somme[i] += v; b.carre[i] += v * v
            if v < b.mini[i]: b.mini[i] = v
            if v > b.maxi[i]: b.maxi[i] = v
        b.s_theta += self.theta; b.c_theta += self.theta * self.theta
        if ecart > b.max_theta: b.max_theta = ecart
        b.c_vit += self.vitesse * self.vitesse; b.c_hors += hors2; b.s_norme += norme; b.c_norme += norme * norme; b.n += 1
        self.k += 1
        if b.n == PAS:                                             # ---- fin de bloc = fin de fenêtre (toutes les secondes)
            if self.blocs_pleins < 2:
                self.blocs_pleins += 1
            if self.blocs_pleins >= 2:
                sortie["fenetre"] = True
        return sortie

    def rotation_bloc(self):
        "À appeler après avoir lu les descripteurs d'une fin de fenêtre : oublie la vieille répétition, change de bloc."
        if self.blocs[self.i_bloc].n != PAS:
            return
        if self.etat == E_REPOS and self.k - self.k_fin >= FENETRE and self.rep_active:
            self.rep_active = False                                # la répétition est sortie de la fenêtre : on l'oublie
            self.A = self.T = self.r = self.e_mj = 0.0; self.montee_finie = 0
        self.i_bloc ^= 1; self.blocs[self.i_bloc].vider()

    def pas(self, brut):
        """Traite une mesure brute (ax, ay, az, gx, gy, gz en LSB). Renvoie un dictionnaire d'événements :
        'fin_montee', 'fin_repetition' (True) et 'fenetre' = (descripteurs B, descripteurs C) à chaque fin de fenêtre."""
        sortie = self.pas_sans_rotation(brut)
        if "fenetre" in sortie:
            sortie["fenetre"] = (self.descripteurs_b(), self.descripteurs_c())
        self.rotation_bloc()
        return sortie

    # ---- 4. descripteurs ------------------------------------------------------------------------------------------
    def descripteurs_b(self):
        "(B) Les 24 statistiques du cahier : moyenne, écart type, min, max des 6 axes sur la fenêtre (g et °/s)."
        b0, b1 = self.blocs; n = b0.n + b1.n; f = []
        for i in range(6):
            ech = 1.0 / ACC_LSB_PAR_G if i < 3 else 1.0 / GYR_LSB_PAR_DPS
            somme = b0.somme[i] + b1.somme[i]
            var = float(n * (b0.carre[i] + b1.carre[i]) - somme * somme) / (n * n)      # variance exacte, calculée en entiers
            f += [somme / n * ech, math.sqrt(var) * ech, min(b0.mini[i], b1.mini[i]) * ech, max(b0.maxi[i], b1.maxi[i]) * ech]
        return f

    def descripteurs_c(self):
        "(C) Les indicateurs physiques de la répétition en cours + quelques statistiques de la fenêtre."
        b0, b1 = self.blocs; n = b0.n + b1.n
        moy = (b0.s_theta + b1.s_theta) / n; var = (b0.c_theta + b1.c_theta) / n - moy * moy
        mn = (b0.s_norme + b1.s_norme) / n; vn = (b0.c_norme + b1.c_norme) / n - mn * mn
        actif = self.rep_active
        return [min(self.A, 180.0) if actif else 0.0, min(self.T, 6.0) if actif else 0.0,
                min(self.r, 6.0) if actif else 0.0, min(self.e_mj, 1.0) if actif else 0.0,
                float(self.montee_finie) if actif else 0.0,
                max(b0.max_theta, b1.max_theta), math.sqrt(var if var > 0 else 0.0),
                math.sqrt((b0.c_vit + b1.c_vit) / n), math.sqrt((b0.c_hors + b1.c_hors) / n), math.sqrt(vn if vn > 0 else 0.0)]


def rejouer(flux):
    """Passe un flux entier dans la chaîne et renvoie, pour chaque fenêtre : descripteurs B et C, étiquette vraie,
    numéro de l'événement dominant, ainsi que l'angle estimé à chaque échantillon et les fins de répétition détectées.
    'C_fin' / 'y_fin' : descripteurs (C) lus à l'instant où la machine à états signale une fin de répétition, et classe
    vraie du geste qui vient de se terminer (AUTRE si la machine à états s'est déclenchée sans qu'il y ait d'exercice)."""
    import numpy as np
    chaine = ChaineArduino()
    brut = flux["brut"].tolist(); etiquette = flux["etiquette"]; numero = flux["numero"]
    fb, fc, y, ev, fin_k, theta, etats, fins, c_fin, y_fin = [], [], [], [], [], [], [], [], [], []
    for k, mesure in enumerate(brut):
        s = chaine.pas_sans_rotation(mesure)
        theta.append(chaine.theta); etats.append(chaine.etat)
        if "fin_repetition" in s:
            fins.append((k, chaine.A, chaine.T, chaine.r, chaine.e_mj))
            recents = etiquette[max(0, k - 25):k + 1]; recents = recents[recents != 3]      # geste en cours dans la dernière demi-seconde
            c_fin.append(chaine.descripteurs_c()); y_fin.append(int(np.bincount(recents).argmax()) if len(recents) else 4)
        if "fenetre" in s:
            a = k + 1 - FENETRE
            compte = np.bincount(etiquette[a:k + 1], minlength=5)
            y.append(int(compte.argmax()))
            nums = numero[a:k + 1]; nums = nums[nums >= 0]
            ev.append(int(np.bincount(nums).argmax()) if len(nums) and compte.argmax() != 3 else -1)
            fb.append(chaine.descripteurs_b()); fc.append(chaine.descripteurs_c()); fin_k.append(k)
        chaine.rotation_bloc()
    return dict(B=np.array(fb, np.float32).reshape(-1, 24), C=np.array(fc, np.float32).reshape(-1, 10), y=np.array(y, np.int8),
                evenement=np.array(ev, np.int32), fin=np.array(fin_k, np.int32), theta=np.array(theta, np.float32),
                etat=np.array(etats, np.int8), fins=fins, C_fin=np.array(c_fin, np.float32).reshape(-1, 10), y_fin=np.array(y_fin, np.int8))
