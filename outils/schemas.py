"""Dessine les deux schémas demandés par la grille d'évaluation : architecture (matériel + logiciel) et câblage.
Usage : python outils/schemas.py   -> figures/schema_architecture.png, figures/schema_cablage.png
Le câblage reprend exactement les broches déclarées dans arduino/movewise/movewise.ino."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENCRE, GRIS, BLEU, ORANGE, VERT, FOND = "#191919", "#666666", "#1f4e79", "#c8611a", "#2b7a4b", "#f4f6f8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def boite(ax, x, y, w, h, titre, lignes=(), couleur=BLEU, fond="white", taille=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fond, ec=couleur, lw=1.6))
    ax.text(x + w / 2, y + h - 0.16, titre, ha="center", va="top", color=couleur, weight="bold", fontsize=taille)
    for i, t in enumerate(lignes):
        ax.text(x + w / 2, y + h - 0.50 - 0.27 * i, t, ha="center", va="top", color=ENCRE, fontsize=8.5)


def fleche(ax, a, b, texte="", dy=0.10, couleur=GRIS, style="-|>"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=style, color=couleur, lw=1.4, shrinkA=2, shrinkB=2))
    if texte:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, texte, ha="center", va="bottom", color=GRIS, fontsize=8)


# ---- Schéma d'architecture -----------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.4, 5.9)); ax.set_xlim(0, 13.4); ax.set_ylim(0, 5.9); ax.axis("off")
boite(ax, 0.1, 3.7, 1.9, 1.25, "MPU-6050", ["I²C, 50 Hz, 6 entiers", "±4 g, ±500 °/s"], ORANGE)
boite(ax, 0.1, 2.0, 1.9, 1.05, "HC-SR04", ["distance du patient", "d = c t / 2"], ORANGE)
ax.add_patch(FancyBboxPatch((2.45, 1.65), 5.75, 3.9, boxstyle="round,pad=0.02,rounding_size=0.08", fc=FOND, ec=BLEU, lw=1.8))
ax.text(5.32, 5.43, "ARDUINO UNO — ATmega328P (Edge)", ha="center", va="top", color=BLEU, weight="bold")
boite(ax, 2.6, 3.55, 1.75, 1.35, "Angle θ", ["gravité +", "gyroscope (filtre", "complémentaire)"], BLEU, taille=9.5)
boite(ax, 4.45, 3.55, 1.75, 1.35, "Machine à états", ["repos / montée /", "descente", "A, T, r, e_mj"], BLEU, taille=9.5)
boite(ax, 6.3, 3.55, 1.75, 1.35, "Réseau int8", ["10 → 16 → 5", "261 paramètres", "5 classes"], BLEU, taille=9.5)
boite(ax, 2.6, 1.85, 2.65, 1.1, "Fenêtre de 2 s en flux", ["recouvrement 50 %", "2 blocs de 1 s"], BLEU, taille=9.5)
boite(ax, 5.4, 1.85, 2.65, 1.1, "Règles du cahier", ["confiance < 0,5 → AUTRE", "1 verdict par répétition"], BLEU, taille=9.5)
boite(ax, 8.75, 4.3, 2.0, 0.95, "LED RGB + buzzer", ["vert + bip / orange"], VERT)
boite(ax, 8.75, 1.95, 2.0, 0.95, "2 servos SG90", ["tourelle pan-tilt"], VERT)
boite(ax, 11.3, 2.3, 2.0, 2.95, "RASPBERRY PI 4", ["caméra", "MediaPipe Pose", "angle de référence", "suivi du patient", "journal de séance", "(Edge)"], BLEU)
boite(ax, 11.3, 0.3, 2.0, 1.4, "PC LOCAL", ["bilan pour le kiné", "3 questions", "aucun cloud (Fog)"], GRIS)
boite(ax, 2.45, 0.2, 5.75, 1.15, "Simulation avant câblage", ["Pygame + Python : même chaîne que le code C", "ATmega328P simulé par simavr pour les budgets"], GRIS)
fleche(ax, (2.0, 4.3), (2.6, 4.3))
fleche(ax, (4.35, 4.2), (4.45, 4.2)); fleche(ax, (6.2, 4.2), (6.3, 4.2))
fleche(ax, (3.47, 3.55), (3.47, 2.95)); fleche(ax, (5.25, 2.4), (5.4, 2.4)); fleche(ax, (7.17, 3.55), (7.17, 2.95))
fleche(ax, (2.0, 2.5), (2.45, 2.5))
fleche(ax, (8.2, 4.75), (8.75, 4.75)); fleche(ax, (8.2, 2.4), (8.75, 2.4))
fleche(ax, (8.2, 3.6), (11.3, 3.6), "série USB : décisions → ← servos", dy=0.05, style="<|-|>")
fleche(ax, (12.3, 2.3), (12.3, 1.7), "", style="-|>")
fig.savefig(os.path.join(ICI, "figures", "schema_architecture.png"), dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---- Schéma de câblage ------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12.6, 6.9)); ax.set_xlim(0, 12.6); ax.set_ylim(-0.75, 6.15); ax.axis("off")
ax.add_patch(FancyBboxPatch((4.75, 0.9), 2.9, 4.9, boxstyle="round,pad=0.02,rounding_size=0.08", fc=FOND, ec=BLEU, lw=1.8))
ax.text(6.2, 5.68, "ARDUINO UNO", ha="center", va="top", color=BLEU, weight="bold", fontsize=11)
gauche = [("A4 (SDA)", 5.0), ("A5 (SCL)", 4.6), ("5 V", 4.1), ("GND", 3.7), ("D11", 2.6), ("D12", 2.2), ("USB", 1.3)]
droite = [("D5", 5.0), ("D6", 4.6), ("D7", 4.2), ("D8", 3.5), ("D9", 2.6), ("D10", 2.2), ("GND", 1.3)]
for nom, y in gauche: ax.text(4.87, y, nom, va="center", fontsize=9, color=ENCRE)
for nom, y in droite: ax.text(7.53, y, nom, va="center", ha="right", fontsize=9, color=ENCRE)
fil = lambda a, b, c=GRIS: ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=1.6)
boite(ax, 0.1, 3.5, 3.1, 1.9, "MPU-6050 (module GY-521)", ["SDA → A4", "SCL → A5", "VCC → 5 V", "GND → GND", "adresse I²C 0x68"], ORANGE)
for y in (5.0, 4.6, 4.1, 3.7): fil((3.2, y), (4.75, y), ORANGE)
boite(ax, 0.1, 1.6, 3.1, 1.5, "HC-SR04", ["Trig → D11", "Echo → D12", "VCC → 5 V, GND → GND"], ORANGE)
for y in (2.6, 2.2): fil((3.2, y), (4.75, y), ORANGE)
boite(ax, 0.1, 0.25, 3.1, 1.0, "Raspberry Pi 4", ["câble USB : série 115 200 bauds"], BLEU)
fil((3.2, 0.75), (4.0, 0.75), BLEU); fil((4.0, 0.75), (4.0, 1.3), BLEU); fil((4.0, 1.3), (4.75, 1.3), BLEU)
boite(ax, 9.1, 4.05, 3.4, 1.55, "LED RGB (cathode commune)", ["rouge → D5, vert → D6, bleu → D7", "une résistance de 220 Ω par couleur", "cathode → GND"], VERT)
for y in (5.0, 4.6, 4.2): fil((7.65, y), (9.1, y), VERT)
boite(ax, 9.1, 3.05, 3.4, 0.8, "Buzzer", ["+ → D8, − → GND"], VERT)
fil((7.65, 3.5), (9.1, 3.5), VERT)
boite(ax, 9.1, 1.4, 3.4, 1.45, "2 servomoteurs SG90", ["signal pan → D9, signal tilt → D10", "+5 V : alimentation SÉPARÉE", "masse commune avec l'Arduino"], VERT)
for y in (2.6, 2.2): fil((7.65, y), (9.1, y), VERT)
boite(ax, 9.1, 0.25, 3.4, 0.9, "Alimentation 5 V, 2 A", ["+ → servos ; − → GND commun"], GRIS)
fil((7.65, 1.3), (8.6, 1.3), ENCRE); fil((8.6, 1.3), (8.6, 0.7), ENCRE); fil((8.6, 0.7), (9.1, 0.7), ENCRE)
ax.text(6.3, -0.4, "Ne jamais alimenter les servomoteurs par la broche 5 V de l'Arduino : la carte redémarre quand ils forcent.\n"
        "Condensateur de 470 µF conseillé sur leur alimentation.", ha="center", va="center", fontsize=9, color=GRIS)
fig.savefig(os.path.join(ICI, "figures", "schema_cablage.png"), dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("figures/schema_architecture.png et figures/schema_cablage.png écrits")
