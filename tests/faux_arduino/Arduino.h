/* Faux en-têtes Arduino : servent UNIQUEMENT à vérifier la syntaxe de movewise.ino sans l'IDE (tests/verifier_ino.sh). */
#ifndef ARDUINO_H
#define ARDUINO_H
#include <stdint.h>
#include <stdio.h>
#include <avr/pgmspace.h>
#define HIGH 1
#define LOW 0
#define OUTPUT 1
#define INPUT 0
#define F(x) (x)
#define constrain(x, a, b) ((x) < (a) ? (a) : ((x) > (b) ? (b) : (x)))
typedef bool boolean;
uint32_t micros(); uint32_t millis(); void delay(uint32_t); void delayMicroseconds(uint16_t);
void pinMode(uint8_t, uint8_t); void digitalWrite(uint8_t, uint8_t); void tone(uint8_t, uint16_t, uint32_t);
uint32_t pulseIn(uint8_t, uint8_t, uint32_t);
struct FauxSerie { void begin(long); int available(); int read(); template <class T> void print(T); template <class T> void println(T); };
extern FauxSerie Serial;
#endif
