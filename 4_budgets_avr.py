"""Étape 4 — Budgets TinyML mesurés pour l'ATmega328P (Arduino Uno), sans carte.

  * Flash et RAM : le code C de la carte est compilé par avr-gcc pour l'ATmega328P, avr-size donne les tailles ;
  * temps de calcul : le programme tourne dans simavr (simulateur de l'ATmega328P à 16 MHz, exact au cycle près) sur
    30 s de mesures d'une personne de test ; la minuterie 1 du microcontrôleur chronomètre chaque étape ;
  * pile : la RAM libre est « peinte » au démarrage, on compte ce qui a été écrasé.
Il manque ce que seule la vraie carte peut dire : le noyau Arduino, Wire (I2C), Servo et Serial (voir README).
Usage : python 4_budgets_avr.py     (Linux : apt install gcc-avr avr-libc simavr)
"""
import os, subprocess, json, re, shutil, sys
import numpy as np
from movewise.config import RACINE, RESULTATS, ARDUINO

banc = os.path.join(RACINE, "arduino", "banc_avr")
if not shutil.which("avr-gcc"):
    sys.exit("avr-gcc introuvable : installez gcc-avr, avr-libc et simavr (Linux/WSL), ou lisez resultats/budgets_avr.json fourni.")
# 30 s de mesures brutes d'une personne de test (série TROP_RAPIDE puis CORRECTE) -> essai.h
donnees = open(os.path.join(RACINE, "tests", "flux_test.bin"), "rb").read(); pos = 0; flux = []
while pos < len(donnees):
    n = int(np.frombuffer(donnees, "<i4", 1, pos)[0]); pos += 4
    flux.append(np.frombuffer(donnees, "<i2", n * 6, pos).reshape(n, 6)); pos += n * 12
essai = np.concatenate([flux[6][:750], flux[0][50:800]])            # 15 s de gestes rapides + 15 s de gestes corrects
with open(os.path.join(banc, "essai.h"), "w", encoding="utf-8") as f:
    f.write(f"#define N_ESSAI {len(essai)}\nstatic const int16_t ESSAI[N_ESSAI][6] PROGMEM = {{\n")
    f.write(",\n".join("{" + ",".join(map(str, l)) + "}" for l in essai.tolist())); f.write("\n};\n")

def compiler(variante, taille):
    elf = os.path.join(banc, f"banc_{'taille' if taille else 'temps'}_{variante}.elf")
    cmd = ["avr-gcc", "-mmcu=atmega328p", "-DF_CPU=16000000UL", "-Os", "-std=gnu99", "-ffunction-sections", "-fdata-sections",
           "-Wl,--gc-sections", f"-DVARIANTE={variante}", "-I", ARDUINO, "-I", banc, os.path.join(banc, "banc_avr.c"), "-lm", "-o", elf]
    subprocess.run(cmd + (["-DTAILLE"] if taille else []), check=True)
    t = subprocess.run(["avr-size", elf], capture_output=True, text=True).stdout.splitlines()[1].split()
    return elf, int(t[0]), int(t[1]), int(t[2])                      # text, data, bss

# Ce que Python calcule sur les mêmes mesures : la suite des classes doit être la même sur le microcontrôleur simulé
from movewise import chaine as CH, modele as M, decision as DEC
modele = DEC.charger_modele(); attendu = {"B": 0, "C": 0}; ch = CH.ChaineArduino()
for m in essai.tolist():
    if "fenetre" in ch.pas_sans_rotation(m):
        for v, d in (("B", ch.descripteurs_b()), ("C", ch.descripteurs_c())):
            attendu[v] = (attendu[v] * 31 + int(M.predire_int8(modele[v], np.array([d], np.float32))[0][0])) & 0xFFFF
    ch.rotation_bloc()

bilan = {}
for variante, nom in ((1, "B"), (2, "C")):
    _, text, data, bss = compiler(variante, True)
    elf, *_ = compiler(variante, False)
    sortie = subprocess.run(["simavr", "-m", "atmega328p", "-f", "16000000", elf], capture_output=True, text=True, timeout=600)
    mesures = {k: int(v) for k, v in re.findall(r"([a-z_]+)=(-?\d+)", re.sub(r"\x1b\[[0-9;]*m", "", sortie.stdout + sortie.stderr))}
    bilan[nom] = dict(flash_octets=text + data, ram_statique_octets=data + bss, **mesures)
    bilan[nom]["memes_classes_que_python"] = bool(mesures.get("signature_classes") == attendu[nom])
    b = bilan[nom]
    print(f"Variante ({nom}) : Flash {b['flash_octets']} o ({100*b['flash_octets']/32256:.1f} % de 32 256) | RAM statique {b['ram_statique_octets']} o"
          f" + pile {b.get('pile_octets', '?')} o = {b['ram_statique_octets'] + b.get('pile_octets', 0)} o ({100*(b['ram_statique_octets'] + b.get('pile_octets', 0))/2048:.1f} % de 2 048)")
    print(f"   un échantillon : {b.get('pas_moyen_us')} µs en moyenne, {b.get('pas_max_us')} µs au pire | descripteurs {b.get('descripteurs_max_us')} µs"
          f" | réseau int8 {b.get('reseau_max_us')} µs | fenêtres {b.get('fenetres')}, répétitions {b.get('repetitions')}"
          f" | mêmes classes que Python : {'OUI' if b['memes_classes_que_python'] else 'NON'}")
json.dump(bilan, open(os.path.join(RESULTATS, "budgets_avr.json"), "w", encoding="utf-8"), indent=1)
