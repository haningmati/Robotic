"""Écrit arduino/movewise/model.h : les poids int8 des deux réseaux et les seuils des règles, pour la carte."""
import os, time, hashlib
import numpy as np
from .config import ARDUINO, SEUIL_CONFIANCE, AUTRE


def _flottant(x):
    "Écrit un nombre flottant en C : toujours avec un point ou un exposant (6 -> 6.0f)."
    t = f"{float(x):.7g}"
    return (t if ("." in t or "e" in t) else t + ".0") + "f"


def _tableau(type_c, nom, valeurs, par_ligne=16, fmt="{}"):
    v = [_flottant(x) if fmt == "f" else fmt.format(x) for x in np.asarray(valeurs).ravel()]
    lignes = [", ".join(v[i:i + par_ligne]) for i in range(0, len(v), par_ligne)]
    return f"static const {type_c} {nom}[{len(v)}] PROGMEM = {{\n  " + ",\n  ".join(lignes) + "\n};\n"


def ecrire_model_h(q_b, q_c, seuils, infos="", chemin=None, autotest=None):
    chemin = chemin or os.path.join(ARDUINO, "model.h")
    empreinte = hashlib.sha1(q_b["W1"].tobytes() + q_c["W1"].tobytes() + q_c["W2"].tobytes()).hexdigest()[:8]
    t = ["/* model.h — GÉNÉRÉ par 3_modele_final.py : ne pas modifier à la main.",
         f" * {infos}", f" * version {empreinte} */", "#ifndef MODEL_H", "#define MODEL_H",
         f'#define MODELE_VERSION "{empreinte}"', "#define N_CLASSES 5", "#define N_CACHES 16", "#define N_ENTREES_MAX 24",
         f"#define CLASSE_AUTRE {AUTRE}", f"#define SEUIL_CONFIANCE {SEUIL_CONFIANCE:.2f}f", "",
         "/* (A) Règles seules : seuils réglés sur les personnes d'entraînement */",
         f"#define A_MIN_DEG {seuils['a_min']:.1f}f", f"#define T_MIN_S {seuils['t_min']:.2f}f",
         f"#define SEUIL_ACTIVITE_DEG {seuils['activite']:.1f}f", f"#define K_HORS_PLAN {seuils['k_hors']:.2f}f",
         f"#define V_AUTRE_DPS {seuils['v_autre']:.1f}f", ""]
    for nom, q in (("B", q_b), ("C", q_c)):
        n = len(q["mu"])
        t += [f"/* ({nom}) réseau {n} -> 16 -> 5 en entiers 8 bits */",
              _tableau("float", f"{nom}_MU", q["mu"], 6, "f"), _tableau("float", f"{nom}_K", q["k_entree"], 6, "f"),
              _tableau("int8_t", f"{nom}_W1", q["W1"]), _tableau("int32_t", f"{nom}_B1", q["b1"], 8),
              _tableau("int8_t", f"{nom}_W2", q["W2"]), _tableau("int32_t", f"{nom}_B2", q["b2"], 8),
              f"#define {nom}_M1 {q['m1']}L", f"#define {nom}_D1 {q['d1']}", f"#define {nom}_S_SORTIE {_flottant(q['s_sortie'])}", ""]
    if autotest is not None:                              # auto-test au démarrage : une fenêtre connue et la classe attendue
        t += ["/* Auto-test au démarrage : descripteurs (C) d'une fenêtre connue, et la réponse attendue du réseau (C) */",
              _tableau("float", "AUTOTEST_C", autotest[0], 5, "f"), f"#define AUTOTEST_CLASSE {int(autotest[1])}", ""]
    t.append("#endif")
    open(chemin, "w", encoding="utf-8").write("\n".join(t) + "\n")
    return empreinte
