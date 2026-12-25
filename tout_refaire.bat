@echo off
rem Refait tous les resultats dans l'ordre (environ 10 minutes). Les etapes avec gcc / avr-gcc sont facultatives.
python 1_donnees_reelles.py || exit /b
python 2_etude_ABC.py || exit /b
python 3_modele_final.py || exit /b
python tests\test_c_python.py
python 4_budgets_avr.py
python 6_figures.py
