"""MoveWise Coach — simulation temps réel et modèle embarqué (voir README.md)."""
import sys

for _flux in (sys.stdout, sys.stderr):          # Windows : afficher les accents et les symboles (°, µ, ≤) même vers un fichier
    try:
        _flux.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
