#include "Arduino.h"
struct FauxWire { void begin(); void setClock(long); void beginTransmission(uint8_t); void write(uint8_t); uint8_t endTransmission(bool = true); uint8_t requestFrom(uint8_t, uint8_t); int read(); };
extern FauxWire Wire;
