"""Vérification imposée par le cahier : « la sortie du code C = la sortie de Python, fenêtre par fenêtre ».

Le code de la carte (arduino/movewise/movewise_core.h) est compilé pour le PC, rejoue tous les flux des personnes de
test (tests/flux_test.bin), et ses sorties sont comparées à celles de la chaîne Python (movewise/chaine.py).
Usage : python tests/test_c_python.py      (il faut gcc ; sous Windows : MinGW ou WSL)
"""
import os, subprocess, sys, json
import numpy as np
ici = os.path.dirname(os.path.abspath(__file__)); racine = os.path.dirname(ici); sys.path.insert(0, racine)
from movewise import chaine as CH, modele as M, decision as DEC
from movewise.config import RESULTATS

exe = os.path.join(ici, "banc_pc.exe" if os.name == "nt" else "banc_pc")
subprocess.run(["gcc", "-O2", "-std=c99", "-Wall", "-I", os.path.join(racine, "arduino", "movewise"),
                os.path.join(ici, "banc_pc.c"), "-lm", "-o", exe], check=True)
subprocess.run([exe, os.path.join(ici, "flux_test.bin"), os.path.join(ici, "sortie_c.txt")], check=True)

modele = DEC.charger_modele()
c_fen, c_rep = {}, {}
for ligne in open(os.path.join(ici, "sortie_c.txt"), encoding="utf-8"):
    p = ligne.split()
    if p[0] == "F":
        c_fen[(int(p[1]), int(p[2]))] = (int(p[3]), float(p[4]), int(p[5]), float(p[6]), np.array(p[7:41], float), float(p[41]), int(p[42]))
    else:
        c_rep[(int(p[1]), int(p[2]))] = np.array(p[3:], float)

brut = open(os.path.join(ici, "flux_test.bin"), "rb").read(); pos = 0; numero = 0
n_fen = accord_b = accord_c = accord_a = n_rep = reps_communes = 0; ecart_desc = np.zeros(34); ecart_rep = np.zeros(4); ecart_theta = 0.0
while pos < len(brut):
    n = int(np.frombuffer(brut, "<i4", 1, pos)[0]); pos += 4
    mesures = np.frombuffer(brut, "<i2", n * 6, pos).reshape(n, 6).tolist(); pos += n * 12
    ch = CH.ChaineArduino()
    for k, m in enumerate(mesures):
        s = ch.pas_sans_rotation(m)
        if "fin_repetition" in s:
            n_rep += 1
            if (numero, k) in c_rep:
                reps_communes += 1; ecart_rep = np.maximum(ecart_rep, np.abs(c_rep[(numero, k)] - [ch.A, ch.T, ch.r, ch.e_mj]))
        if "fenetre" in s:
            fb, fc = np.array([ch.descripteurs_b()], np.float32), np.array([ch.descripteurs_c()], np.float32)
            kb = int(M.predire_int8(modele["B"], fb)[0][0]); kc = int(M.predire_int8(modele["C"], fc)[0][0])
            c = c_fen[(numero, k)]
            n_fen += 1; accord_b += kb == c[0]; accord_c += kc == c[2]
            accord_a += int(M.regles(fc, modele["seuils"])[0]) == c[6]
            ecart_desc = np.maximum(ecart_desc, np.abs(np.r_[fb[0], fc[0]] - c[4])); ecart_theta = max(ecart_theta, abs(ch.theta - c[5]))
        ch.rotation_bloc()
    numero += 1
bilan = dict(flux=numero, fenetres=n_fen, accord_A=accord_a / n_fen, accord_B=accord_b / n_fen, accord_C=accord_c / n_fen, repetitions_python=n_rep,
             repetitions_c=len(c_rep), repetitions_au_meme_echantillon=reps_communes, ecart_max_angle_deg=ecart_theta,
             ecart_max_descripteurs_B=float(ecart_desc[:24].max()), ecart_max_descripteurs_C=ecart_desc[24:].round(5).tolist(),
             ecart_max_A_T_r_emj=ecart_rep.round(5).tolist())
json.dump(bilan, open(os.path.join(RESULTATS, "c_vs_python.json"), "w", encoding="utf-8"), indent=1)
print(f"{numero} flux, {n_fen} fenêtres comparées")
print(f"  même classe C et Python : règles (A) {100*bilan['accord_A']:.2f} % | réseau (B) {100*bilan['accord_B']:.2f} % | réseau (C) {100*bilan['accord_C']:.2f} %")
print(f"  fins de répétition : {n_rep} en Python, {len(c_rep)} en C, {reps_communes} au même échantillon")
print(f"  écart maximal : angle {ecart_theta:.4f}° | descripteurs (B) {bilan['ecart_max_descripteurs_B']:.5f} | (C) {max(bilan['ecart_max_descripteurs_C']):.5f}")
