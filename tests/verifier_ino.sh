#!/bin/sh
# Vérifie la syntaxe de movewise.ino avec avr-g++ et de faux en-têtes Arduino (ne remplace pas une compilation dans l'IDE).
cd "$(dirname "$0")/.." && for v in "'A'" "'B'" "'C'"; do
  sed "s/#define VARIANTE 'C'/#define VARIANTE $v/" arduino/movewise/movewise.ino > /tmp/movewise_ino.cpp
  avr-g++ -mmcu=atmega328p -std=gnu++11 -fsyntax-only -Wall -I tests/faux_arduino -I arduino/movewise -include Arduino.h /tmp/movewise_ino.cpp && echo "syntaxe OK variante $v"
done
