"""Étape 5 — Le simulateur temps réel de MoveWise Coach.

    python 5_simulateur.py                  session interactive (clavier), patient virtuel aux gestes réels
    python 5_simulateur.py --demo           démonstration automatique de 125 s (cas normaux, cas limites, sécurité)
    python 5_simulateur.py --webcam         TEST RÉEL : votre bras devant la webcam pilote le capteur virtuel
    python 5_simulateur.py --video f.mp4    idem à partir d'une vidéo (par exemple une vidéo de REHAB24-6)
    python 5_simulateur.py --demo --sans-ecran --capture resultats/images_demo     enregistre la vidéo de secours
Options : --mode C|B|A, --camera 1 (autre webcam), --bras gauche.
À la fin : le bilan de séance est enregistré dans seances/ (fichier local, rien ne part sur Internet).
"""
import argparse, json, os, time, subprocess, shutil
from movewise import simulateur as S
from movewise.config import RACINE, RESULTATS

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--demo", action="store_true"); p.add_argument("--webcam", action="store_true"); p.add_argument("--video")
p.add_argument("--camera", type=int, default=0); p.add_argument("--bras", default="droit", choices=["droit", "gauche"]); p.add_argument("--mode", default="C", choices=["A", "B", "C"])
p.add_argument("--sans-ecran", action="store_true"); p.add_argument("--capture"); p.add_argument("--duree", type=float)
a = p.parse_args()
source = a.video if a.video else (a.camera if a.webcam else None)
journal, mesures, bilan, sim = S.simulateur(duree_max=a.duree or (S.DUREE_DEMO if a.demo else None), scenario=S.scenario_demo() if a.demo else None,
                                            webcam=source, bras=a.bras, mode=a.mode, sans_ecran=a.sans_ecran, capture=a.capture,
                                            temps_reel=not (a.sans_ecran and a.capture))
print("\n".join(journal))
print("\nBILAN DE SÉANCE"); print(json.dumps(bilan, indent=1, ensure_ascii=False))
dossier = os.path.join(RACINE, "seances"); os.makedirs(dossier, exist_ok=True)
nom = os.path.join(dossier, time.strftime("seance_%Y%m%d_%H%M%S"))
json.dump(dict(bilan=bilan, journal=journal, mesures=mesures, angles=sim.angles, vision=sim.vision_mesures), open(nom + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Bilan enregistré :", nom + ".json")
if a.capture and shutil.which("ffmpeg"):                    # assemble les images en une vidéo de secours
    video = os.path.join(RESULTATS, "demo_simulateur.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(a.capture, "image_%05d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", video], check=True)
    print("Vidéo :", video)
