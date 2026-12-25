/* MoveWise Coach — programme de l'Arduino Uno (ATmega328P).
 *
 * Toutes les 20 ms : lecture du MPU-6050, angle du bras, machine à états, statistiques en flux (movewise_core.h).
 * Toutes les secondes (fin de fenêtre de 2 s) : classe de la fenêtre, envoyée au Raspberry Pi.
 * À la fin de chaque répétition : verdict immédiat -> LED RGB et buzzer (règles du cahier des charges).
 *
 * Câblage (voir README) : MPU-6050 en I2C (A4 = SDA, A5 = SCL) ; LED RGB sur 5 (rouge), 6 (vert), 7 (bleu) ;
 * buzzer sur 8 ; servomoteurs pan 9 et tilt 10 (alimentation 5 V SÉPARÉE, masse commune) ; HC-SR04 : trig 11, écho 12.
 * Liaison série 115200 bauds avec le Raspberry Pi :
 *   carte -> Pi : "F,classe,confiance%,angle,temps_us"  (chaque fenêtre)
 *                 "V,classe,confiance%,A,T_ms,r%,e_mj‰"  (chaque répétition)   "D,distance_mm"   "E,message"
 *   Pi -> carte : "S,pan,tilt\n"  (consigne des servomoteurs, en degrés)
 *
 * NON COMPILÉ avec l'IDE Arduino dans ce dépôt (pas de carte ni d'IDE disponibles) : seul le cœur movewise_core.h a
 * été compilé pour l'ATmega328P et mesuré (4_budgets_avr.py). Mesurez Flash, RAM et micros() sur votre carte.
 */
#include <Wire.h>
#include <Servo.h>
#include "movewise_core.h"

#define VARIANTE 'C'                     /* 'C' : IA + physique (retenue) ; 'B' : IA seule ; 'A' : règles seules */
const uint8_t LED_R = 5, LED_V = 6, LED_B = 7, BUZZER = 8, SERVO_PAN = 9, SERVO_TILT = 10, TRIG = 11, ECHO = 12;
const uint8_t MPU = 0x68;

Chaine chaine;
Servo pan, tilt;
uint32_t t_prochain = 0, t_led = 0, t_ultrason = 0, t_derniere_mesure = 0;
uint8_t compte_correctes = 0;
char ligne[20]; uint8_t n_ligne = 0;

void led(uint8_t r, uint8_t v, uint8_t b) { digitalWrite(LED_R, r); digitalWrite(LED_V, v); digitalWrite(LED_B, b); }

void ecrire_mpu(uint8_t registre, uint8_t valeur) { Wire.beginTransmission(MPU); Wire.write(registre); Wire.write(valeur); Wire.endTransmission(); }

bool lire_mpu(int16_t brut[6]) {         /* 14 octets : accélération, température (ignorée), gyroscope */
  Wire.beginTransmission(MPU); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(MPU, (uint8_t)14) != 14) return false;
  for (uint8_t i = 0; i < 7; i++) {
    int16_t v = (int16_t)((Wire.read() << 8) | Wire.read());
    if (i < 3) brut[i] = v; else if (i > 3) brut[i - 1] = v;
  }
  return true;
}

void envoyer(char type, int a, int b, int c, long d) {
  Serial.print(type); Serial.print(','); Serial.print(a); Serial.print(','); Serial.print(b); Serial.print(',');
  Serial.print(c); Serial.print(','); Serial.println(d);
}

/* Règles du cahier : CORRECTE -> LED verte + bip ; à corriger -> LED orange ; REPOS / AUTRE -> rien. */
void agir(uint8_t classe) {
  if (classe == 0) { led(0, 1, 0); tone(BUZZER, 880, 150); compte_correctes++; t_led = millis() + 1000; }
  else if (classe == 1 || classe == 2) { led(1, 1, 0); t_led = millis() + 1000; }   /* rouge + vert = orange */
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_R, OUTPUT); pinMode(LED_V, OUTPUT); pinMode(LED_B, OUTPUT); pinMode(BUZZER, OUTPUT);
  pinMode(TRIG, OUTPUT); pinMode(ECHO, INPUT);
  pan.attach(SERVO_PAN); tilt.attach(SERVO_TILT); pan.write(90); tilt.write(90);
  Wire.begin(); Wire.setClock(400000);
  ecrire_mpu(0x6B, 0x00);                /* sortie de veille */
  ecrire_mpu(0x1A, 0x03);                /* filtre interne 44 Hz */
  ecrire_mpu(0x1B, 0x08);                /* gyroscope +-500 deg/s (65,5 LSB par deg/s) */
  ecrire_mpu(0x1C, 0x08);                /* accéléromètre +-4 g (8192 LSB par g) */
  chaine_init(&chaine);
  Serial.print(F("MoveWise ")); Serial.print(F(MODELE_VERSION)); Serial.print(F(" variante ")); Serial.println(VARIANTE);
  /* Auto-test au démarrage : le capteur répond-il ? le réseau donne-t-il la bonne classe sur une fenêtre connue ? */
  int16_t brut[6]; float f[10], conf; int32_t z[N_CLASSES];
  for (uint8_t i = 0; i < 10; i++) f[i] = pgm_read_float(&AUTOTEST_C[i]);
  bool ok = lire_mpu(brut) && mlp_int8(&MODELE_C, f, &conf, z) == AUTOTEST_CLASSE;
  Serial.println(ok ? F("E,autotest OK") : F("E,autotest ECHEC"));
  led(!ok, 0, ok); delay(300); led(0, 0, 0);          /* bleu : prêt ; rouge : problème */
  t_prochain = micros();
}

void loop() {
  /* ---- consigne des servomoteurs reçue du Raspberry : "S,pan,tilt" ---- */
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n') {
      ligne[n_ligne] = 0;
      if (ligne[0] == 'S') { int p = 90, t = 90; if (sscanf(ligne, "S,%d,%d", &p, &t) == 2) { pan.write(constrain(90 + p, 10, 170)); tilt.write(constrain(90 + t, 60, 125)); } }
      n_ligne = 0;
    } else if (n_ligne < sizeof(ligne) - 1) ligne[n_ligne++] = ch;
  }
  if ((int32_t)(micros() - t_prochain) < 0) return;    /* pas encore l'heure : 50 Hz réguliers */
  t_prochain += 20000;
  int16_t brut[6];
  if (!lire_mpu(brut)) {                               /* sécurité : capteur muet depuis 0,5 s -> LED rouge, plus de verdict */
    if (millis() - t_derniere_mesure > 500) { led(1, 0, 0); Serial.println(F("E,capteur perdu")); chaine_init(&chaine); t_derniere_mesure = millis(); }
    return;
  }
  t_derniere_mesure = millis();
  uint32_t t0 = micros();
  uint8_t ev = chaine_pas(&chaine, brut);
  float f[24], conf; int32_t z[N_CLASSES]; uint8_t classe;
  if (ev & EV_FENETRE) {                               /* une décision par seconde, envoyée au Raspberry */
#if VARIANTE == 'B'
    descripteurs_b(&chaine, f); classe = mlp_int8(&MODELE_B, f, &conf, z);
#elif VARIANTE == 'A'
    descripteurs_c(&chaine, f); classe = regles(f); conf = 1.0f;
#else
    descripteurs_c(&chaine, f); classe = mlp_int8(&MODELE_C, f, &conf, z);
#endif
    envoyer('F', classe, (int)(conf * 100), (int)chaine.theta, (long)(micros() - t0));
  }
#if VARIANTE != 'B'
  if (ev & EV_FIN_REPETITION) {                        /* verdict immédiat à la fin du geste */
    descripteurs_c(&chaine, f);
#if VARIANTE == 'A'
    classe = regles(f); conf = 1.0f;
#else
    classe = mlp_int8(&MODELE_C, f, &conf, z);
    if (classe == 3) classe = regles(f);               /* le réseau répond REPOS alors qu'un geste finit : seuils physiques */
#endif
    if (classe == 3) classe = CLASSE_AUTRE;
    agir(classe);
    Serial.print(F("V,")); Serial.print(classe); Serial.print(','); Serial.print((int)(conf * 100)); Serial.print(',');
    Serial.print((int)chaine.A); Serial.print(','); Serial.print((int)(chaine.T * 1000)); Serial.print(',');
    Serial.print((int)(chaine.r * 100)); Serial.print(','); Serial.println((int)(chaine.e_mj * 1000));
  }
#endif
  chaine_bloc_suivant(&chaine);
  if (t_led && (int32_t)(millis() - t_led) > 0) { led(0, 0, 0); t_led = 0; }
  /* ---- ultrason : 2 mesures par seconde, hors des fins de fenêtre (pulseIn bloque jusqu'à 14 ms) ---- */
  if (!(ev & EV_FENETRE) && millis() - t_ultrason > 500) {
    t_ultrason = millis();
    digitalWrite(TRIG, HIGH); delayMicroseconds(10); digitalWrite(TRIG, LOW);
    uint32_t echo = pulseIn(ECHO, HIGH, 14000UL);      /* 14 ms : jusqu'à 2,4 m aller-retour */
    Serial.print(F("D,")); Serial.println(echo ? (long)(echo * 0.1716f) : -1L);   /* d = c t / 2, c = 343,2 m/s à 20 degrés C */
  }
}
