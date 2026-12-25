"""Les trois variantes du guide : (A) règles seules, (B) IA seule, (C) IA + physique. Plus la quantification int8.

Le réseau est celui du cahier des charges : une couche cachée de 16 neurones (MLP n -> 16 -> 5), Adam, lr 1e-3,
lots de 32, 100 époques au plus, arrêt anticipé (patience 15). Il est écrit ici en NumPy pour que chaque étape soit
lisible ; l'inférence int8 est faite avec des entiers uniquement, comme sur l'Arduino (movewise_core.h).
"""
import numpy as np
from .config import CORRECTE, AMPLITUDE, RAPIDE, REPOS, AUTRE, SEUIL_CONFIANCE


# ---------------------------------------------------------------------------------------------------------------
# (B) et (C) : le petit réseau de neurones
# ---------------------------------------------------------------------------------------------------------------
class MLP:
    def __init__(self, n_entrees, n_caches=16, n_classes=5, graine=42):
        g = np.random.default_rng(graine)
        self.W1 = g.normal(0, np.sqrt(2.0 / n_entrees), (n_entrees, n_caches)); self.b1 = np.zeros(n_caches)
        self.W2 = g.normal(0, np.sqrt(2.0 / n_caches), (n_caches, n_classes)); self.b2 = np.zeros(n_classes)
        self.mu = np.zeros(n_entrees); self.sigma = np.ones(n_entrees); self.graine = graine

    @property
    def n_parametres(self):
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def _avant(self, Xn):
        h = np.maximum(Xn @ self.W1 + self.b1, 0.0)                 # couche cachée + ReLU
        return h, h @ self.W2 + self.b2                              # scores des 5 classes

    def proba(self, X):
        z = self._avant((X - self.mu) / self.sigma)[1]
        z = z - z.max(1, keepdims=True); e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def predire(self, X, seuil=SEUIL_CONFIANCE):
        "Classe prédite ; règle du cahier : confiance sous le seuil -> AUTRE."
        p = self.proba(X); c = p.argmax(1)
        c[p.max(1) < seuil] = AUTRE
        return c

    def entrainer(self, X, y, Xv, yv, lr=1e-3, lot=32, epoques=100, patience=15):
        g = np.random.default_rng(self.graine)
        self.mu = X.mean(0); self.sigma = X.std(0) + 1e-6           # normalisation apprise sur l'entraînement seulement
        Xn, Xvn = (X - self.mu) / self.sigma, (Xv - self.mu) / self.sigma
        # classes déséquilibrées (beaucoup de REPOS) : chaque classe pèse autant, dans des limites raisonnables
        freq = np.bincount(y, minlength=5) / len(y)
        poids = np.clip(1.0 / (5 * np.maximum(freq, 1e-6)), 0.4, 4.0)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        meilleur, garde, attente, pas = np.inf, [p.copy() for p in params], 0, 0
        Y = np.eye(5)[y]
        for _ in range(epoques):
            ordre = g.permutation(len(Xn))
            for a in range(0, len(ordre), lot):
                i = ordre[a:a + lot]; x = Xn[i]
                h, z = self._avant(x)
                z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
                w = poids[y[i]][:, None]
                dz = w * (p - Y[i]) / w.sum()                        # gradient de l'entropie croisée pondérée
                dh = (dz @ self.W2.T) * (h > 0)
                grads = [x.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)]
                pas += 1
                for k, (prm, gr) in enumerate(zip(params, grads)):   # Adam
                    m[k] = 0.9 * m[k] + 0.1 * gr; v[k] = 0.999 * v[k] + 0.001 * gr * gr
                    prm -= lr * (m[k] / (1 - 0.9 ** pas)) / (np.sqrt(v[k] / (1 - 0.999 ** pas)) + 1e-8)
            zv = self._avant(Xvn)[1]; zv = zv - zv.max(1, keepdims=True)
            perte = float(np.mean(poids[yv] * (np.log(np.exp(zv).sum(1)) - zv[np.arange(len(yv)), yv])))
            if perte < meilleur - 1e-4:
                meilleur, garde, attente = perte, [p.copy() for p in params], 0
            else:
                attente += 1
                if attente >= patience:
                    break
        self.W1, self.b1, self.W2, self.b2 = garde
        return self


# ---------------------------------------------------------------------------------------------------------------
# Quantification int8 après entraînement, et inférence en entiers (identique au code C)
# ---------------------------------------------------------------------------------------------------------------
PLAGE_ENTREE = 6.0          # une entrée normalisée est écrêtée à ±6 écarts types puis codée sur 8 bits


def quantifier(mlp, X_calibration):
    "Transforme les poids flottants en entiers 8 bits. Les échelles sont réglées sur des données d'entraînement."
    s_e = PLAGE_ENTREE / 127.0                                       # échelle de l'entrée
    s_w1 = np.abs(mlp.W1).max() / 127.0; s_w2 = np.abs(mlp.W2).max() / 127.0
    Xn = np.clip((X_calibration - mlp.mu) / mlp.sigma, -PLAGE_ENTREE, PLAGE_ENTREE)
    h = np.maximum(Xn @ mlp.W1 + mlp.b1, 0)
    s_h = max(np.percentile(h, 99.9), 1e-6) / 127.0                  # échelle de la couche cachée
    M = s_e * s_w1 / s_h                                             # facteur de remise à l'échelle : M ~ m1 / 2^d1
    d1 = 0
    while M * (1 << (d1 + 1)) <= 255 and d1 < 30:
        d1 += 1
    q = dict(mu=mlp.mu.astype(np.float32), k_entree=(1.0 / (mlp.sigma * s_e)).astype(np.float32),
             W1=np.round(mlp.W1 / s_w1).astype(np.int8), b1=np.round(mlp.b1 / (s_e * s_w1)).astype(np.int32),
             m1=int(round(M * (1 << d1))), d1=int(d1),
             W2=np.round(mlp.W2 / s_w2).astype(np.int8), b2=np.round(mlp.b2 / (s_h * s_w2)).astype(np.int32),
             s_sortie=np.float32(s_h * s_w2))
    return q


def predire_int8(q, X, seuil=SEUIL_CONFIANCE):
    "Inférence en entiers : renvoie (classes, confiances, scores entiers). Mêmes opérations que movewise_core.h."
    x = (X.astype(np.float32) - q["mu"]) * q["k_entree"]                     # float32, comme sur la carte
    xq = np.clip(np.floor(x + np.float32(0.5)), -127, 127).astype(np.int32)  # arrondi puis écrêtage sur 8 bits
    acc = xq @ q["W1"].astype(np.int32) + q["b1"]                            # accumulateur 32 bits
    h = (acc * q["m1"] + (1 << (q["d1"] - 1))) >> q["d1"]                    # remise à l'échelle : multiplication + décalage
    h = np.clip(h, 0, 127)                                                   # ReLU + écrêtage
    z = h @ q["W2"].astype(np.int32) + q["b2"]                               # scores (entiers 32 bits)
    zf = (z - z.max(1, keepdims=True)).astype(np.float32) * q["s_sortie"]
    conf = 1.0 / np.exp(zf).sum(1)                                           # probabilité de la classe gagnante
    c = z.argmax(1); c[conf < seuil] = AUTRE
    return c, conf, z


def octets_modele(q):
    "Taille du modèle sur la carte (Flash) : poids int8, biais int32, normalisation en float32."
    return q["W1"].size + q["W2"].size + 4 * (q["b1"].size + q["b2"].size) + 4 * (q["mu"].size + q["k_entree"].size) + 4 + 2


# ---------------------------------------------------------------------------------------------------------------
# (A) Règles seules : des seuils sur les indicateurs physiques, réglés sur l'entraînement
# ---------------------------------------------------------------------------------------------------------------
SEUILS_DEFAUT = dict(a_min=65.0, t_min=1.0, activite=9.0, k_hors=1.5, v_autre=25.0)
# Colonnes de C : 0 A, 1 T, 2 r, 3 e_mj, 4 montee_finie, 5 theta_max_fenetre, 6 ect_theta, 7 vitesse_plan, 8 vitesse_hors_plan, 9 ect_norme


def regles(C, s=SEUILS_DEFAUT):
    "Décision par règles : REPOS si rien ne bouge, AUTRE si ça bouge hors du plan, puis les deux seuils du guide."
    A, T, finie, tmax, v_plan, v_hors = C[:, 0], C[:, 1], C[:, 4], C[:, 5], C[:, 7], C[:, 8]
    y = np.full(len(C), CORRECTE)
    y[finie > 0.5] = np.where(A[finie > 0.5] < s["a_min"], AMPLITUDE, np.where(T[finie > 0.5] < s["t_min"], RAPIDE, CORRECTE))
    y[(v_hors > s["k_hors"] * v_plan) & (v_hors > s["v_autre"])] = AUTRE     # ça tourne surtout hors du plan du geste
    y[(A <= 0) & (v_hors > s["v_autre"])] = AUTRE                            # ça bouge sans que l'angle se lève
    y[(tmax < s["activite"]) & (v_hors <= s["v_autre"])] = REPOS             # l'angle n'a presque pas bougé
    return y


def regler_seuils(C, y, tours=3):
    "Cherche, un seuil après l'autre, les valeurs qui donnent la meilleure justesse sur l'entraînement."
    s = dict(SEUILS_DEFAUT)
    grilles = dict(a_min=np.arange(40, 85, 2.5), t_min=np.arange(0.5, 1.8, 0.05), activite=np.arange(5, 46, 1.0),
                   k_hors=np.arange(0.6, 5.01, 0.2), v_autre=np.arange(10, 151, 5.0))
    for _ in range(tours):
        for nom, grille in grilles.items():
            scores = [np.mean(regles(C, {**s, nom: v}) == y) for v in grille]
            s[nom] = float(grille[int(np.argmax(scores))])
    return s


# ---------------------------------------------------------------------------------------------------------------
# Outils d'évaluation du guide (section 9)
# ---------------------------------------------------------------------------------------------------------------
def wilson(p, n, z=1.96):
    "Intervalle de Wilson à 95 % pour une proportion p mesurée sur n essais."
    if n == 0:
        return 0.0, 1.0
    c = p + z * z / (2 * n); e = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); d = 1 + z * z / n
    return (c - e) / d, (c + e) / d


def mcnemar(juste_1, juste_2):
    "Test de McNemar exact : seuls comptent les désaccords b (1 juste, 2 faux) et c (1 faux, 2 juste). Renvoie b, c, p."
    from scipy.stats import binomtest
    b = int(np.sum(juste_1 & ~juste_2)); c = int(np.sum(~juste_1 & juste_2))
    p = 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, float(p)


def rappels(y, pred, n=5):
    "Rappel de chaque classe (part des exemples de la classe bien reconnus)."
    return np.array([np.mean(pred[y == c] == c) if np.any(y == c) else np.nan for c in range(n)])


def verdicts(evenement, pred, flux_id):
    "Verdict par répétition : la classe la plus fréquente parmi les fenêtres de la répétition (hors REPOS)."
    sortie = {}
    for cle in set(zip(flux_id[evenement >= 0].tolist(), evenement[evenement >= 0].tolist())):
        p = pred[(flux_id == cle[0]) & (evenement == cle[1])]
        p2 = p[p != REPOS]
        if len(p2) == 0:
            sortie[cle] = REPOS; continue
        compte = np.bincount(p2, minlength=5)
        gagnants = np.flatnonzero(compte == compte.max())
        sortie[cle] = int(p2[-1]) if len(gagnants) > 1 and p2[-1] in gagnants else int(gagnants[0])
    return sortie
