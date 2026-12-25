#!/bin/sh
# Refait TOUS les résultats dans l'ordre (environ 10 minutes). Chaque étape lit les fichiers écrits par les précédentes.
set -e
cd "$(dirname "$0")"
python3 1_donnees_reelles.py
python3 2_etude_ABC.py                      # étude comparative (A)/(B)/(C) : la plus longue
python3 3_modele_final.py                   # modèle final, int8, robustesse, export model.h
python3 tests/test_c_python.py              # le code C de la carte donne-t-il les mêmes sorties que Python ?
python3 4_budgets_avr.py || echo "(avr-gcc absent : budgets non refaits, resultats/budgets_avr.json fourni est conservé)"
python3 3_modele_final.py > /dev/null       # une seconde fois : le test en flux utilise le temps de calcul mesuré à l'étape 4
python3 6_figures.py > /dev/null && echo "figures et resultats/bilan.md à jour"
