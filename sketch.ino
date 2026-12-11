/*
  MoveWise Coach - Simulation S4 (Wokwi)
  ---------------------------------------
  Arduino Uno + MPU-6050 + LED verte + LED orange + buzzer + bouton.

  Fonctionnement :
  1. Appui sur le bouton -> debut / fin de l'exercice.
  2. Le MPU-6050 est lu 50 fois par seconde (toutes les 20 ms).
  3. Pour chaque fenetre de 2 s (100 echantillons), on calcule AU FIL DE L'EAU
     moyenne, ecart-type, min et max des 6 axes = 24 caracteristiques.
     -> aucun tableau de 100 x 6 valeurs : on economise la RAM (2 Ko sur l'Uno).
  4. Une regle simple a seuils decide de la classe (elle sera remplacee
     par le modele d'IA int8 plus tard) :
        REPOS                  -> aucune action
        TROP_RAPIDE            -> LED orange
        AMPLITUDE_INSUFFISANTE -> LED orange
        CORRECTE               -> LED verte + bip, compteur +1
  5. Tout est affiche dans le moniteur serie.
*/

#include <Wire.h>

// ---------- Broches ----------
const int PIN_BOUTON = 2;
const int PIN_BUZZER = 8;
const int PIN_LED_VERTE = 9;
const int PIN_LED_ORANGE = 10;

// ---------- MPU-6050 ----------
const uint8_t MPU_ADDR = 0x68;

// ---------- Fenetre ----------
const unsigned long PERIODE_MS = 20;   // 50 Hz
const int TAILLE_FENETRE = 100;        // 2 s

// ---------- Seuils de la regle (a ajuster) ----------
const float SEUIL_REPOS_GYRO = 10.0;   // deg/s : en dessous, le bras ne bouge pas
const float SEUIL_RAPIDE_GYRO = 200.0; // deg/s : au dessus, mouvement trop rapide
const float SEUIL_ANGLE_OK = 70.0;     // degres : elevation minimale du bras

// ---------- Accumulateurs (24 caracteristiques) ----------
float somme[6], sommeCarres[6], vmin[6], vmax[6];
float angleMax;
int nbEchantillons = 0;

bool exerciceEnCours = false;
int nbCorrectes = 0, nbACorriger = 0;
unsigned long dernierEchantillon = 0;
bool etatBoutonPrecedent = HIGH;
unsigned long dernierClic = 0;      // anti-rebond du bouton

const char* NOMS_AXES[6] = {"ax", "ay", "az", "gx", "gy", "gz"};

void reinitialiserFenetre() {
  for (int i = 0; i < 6; i++) {
    somme[i] = 0; sommeCarres[i] = 0;
    vmin[i] = 1e9; vmax[i] = -1e9;
  }
  angleMax = 0;
  nbEchantillons = 0;
}

void initialiserMPU() {
  Wire.begin();
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);  // registre PWR_MGMT_1
  Wire.write(0);     // reveil du capteur
  Wire.endTransmission();
}

// Lit le MPU-6050 : acceleration en g, rotation en deg/s
void lireMPU(float v[6]) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);  // premier registre de donnees
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)14);
  int16_t brut[7];
  for (int i = 0; i < 7; i++) {
    brut[i] = (Wire.read() << 8) | Wire.read();
  }
  v[0] = brut[0] / 16384.0;  // ax (g)
  v[1] = brut[1] / 16384.0;  // ay
  v[2] = brut[2] / 16384.0;  // az
  // brut[3] = temperature (ignoree)
  v[3] = brut[4] / 131.0;    // gx (deg/s)
  v[4] = brut[5] / 131.0;    // gy
  v[5] = brut[6] / 131.0;    // gz
}

void ajouterEchantillon(const float v[6]) {
  for (int i = 0; i < 6; i++) {
    somme[i] += v[i];
    sommeCarres[i] += v[i] * v[i];
    if (v[i] < vmin[i]) vmin[i] = v[i];
    if (v[i] > vmax[i]) vmax[i] = v[i];
  }
  // Elevation du bras : angle entre l'axe z du capteur et la verticale
  float norme = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (norme > 0.1) {
    float angle = acos(constrain(v[2] / norme, -1.0f, 1.0f)) * 180.0 / PI;
    if (angle > angleMax) angleMax = angle;
  }
  nbEchantillons++;
}

// Classe 0..4 : 0 CORRECTE, 1 AMPLITUDE_INSUFFISANTE, 2 TROP_RAPIDE, 3 REPOS, 4 AUTRE
const char* NOMS_CLASSES[5] = {"CORRECTE", "AMPLITUDE_INSUFFISANTE", "TROP_RAPIDE", "REPOS", "AUTRE"};

int classer(float gyroMax) {
  if (gyroMax < SEUIL_REPOS_GYRO && angleMax < 15.0) return 3;  // REPOS
  if (gyroMax > SEUIL_RAPIDE_GYRO) return 2;                    // TROP_RAPIDE
  if (angleMax < SEUIL_ANGLE_OK) return 1;                      // AMPLITUDE_INSUFFISANTE
  return 0;                                                     // CORRECTE
}

void agir(int classe) {
  digitalWrite(PIN_LED_VERTE, LOW);
  digitalWrite(PIN_LED_ORANGE, LOW);
  if (classe == 0) {
    digitalWrite(PIN_LED_VERTE, HIGH);
    tone(PIN_BUZZER, 2000, 100);
    nbCorrectes++;
  } else if (classe == 1 || classe == 2) {
    digitalWrite(PIN_LED_ORANGE, HIGH);
    nbACorriger++;
  }
  // REPOS / AUTRE : aucune action (comportement de securite)
}

void traiterFenetre() {
  unsigned long t0 = micros();

  // Calcul des 24 caracteristiques
  float moyenne[6], ecartType[6];
  for (int i = 0; i < 6; i++) {
    moyenne[i] = somme[i] / nbEchantillons;
    float variance = sommeCarres[i] / nbEchantillons - moyenne[i] * moyenne[i];
    ecartType[i] = sqrt(max(variance, 0.0f));
  }
  // Vitesse de rotation maximale (en valeur absolue) sur les 3 axes du gyroscope
  float gyroMax = 0;
  for (int i = 3; i < 6; i++) {
    gyroMax = max(gyroMax, max(fabs(vmin[i]), fabs(vmax[i])));
  }

  int classe = classer(gyroMax);
  unsigned long dureeUs = micros() - t0;
  agir(classe);

  // Affichage
  Serial.println(F("------------------------------------------------"));
  for (int i = 0; i < 6; i++) {
    Serial.print(NOMS_AXES[i]);
    Serial.print(F(" moy=")); Serial.print(moyenne[i], 2);
    Serial.print(F(" et="));  Serial.print(ecartType[i], 2);
    Serial.print(F(" min=")); Serial.print(vmin[i], 2);
    Serial.print(F(" max=")); Serial.println(vmax[i], 2);
  }
  Serial.print(F("Angle max = ")); Serial.print(angleMax, 1);
  Serial.print(F(" deg | Gyro max = ")); Serial.print(gyroMax, 1); Serial.println(F(" deg/s"));
  Serial.print(F(">> Classe : ")); Serial.print(NOMS_CLASSES[classe]);
  Serial.print(F("  (decision en ")); Serial.print(dureeUs); Serial.println(F(" us)"));
  Serial.print(F("Correctes : ")); Serial.print(nbCorrectes);
  Serial.print(F(" | A corriger : ")); Serial.println(nbACorriger);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_BOUTON, INPUT_PULLUP);
  pinMode(PIN_LED_VERTE, OUTPUT);
  pinMode(PIN_LED_ORANGE, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  initialiserMPU();
  reinitialiserFenetre();
  Serial.println(F("MoveWise Coach - simulation S4"));
  Serial.println(F("L'exercice demarre automatiquement. Bouton = fin / reprise."));
  exerciceEnCours = true;
  Serial.println(F("=== Debut de l'exercice ==="));
}

void loop() {
  // Bouton : demarre / arrete l'exercice
  // (anti-rebond : un seul clic compte par demi-seconde)
  bool etatBouton = digitalRead(PIN_BOUTON);
  if (etatBoutonPrecedent == HIGH && etatBouton == LOW && millis() - dernierClic > 500) {
    dernierClic = millis();
    exerciceEnCours = !exerciceEnCours;
    if (exerciceEnCours) {
      nbCorrectes = 0; nbACorriger = 0;
      reinitialiserFenetre();
      Serial.println(F("=== Debut de l'exercice ==="));
    } else {
      digitalWrite(PIN_LED_VERTE, LOW);
      digitalWrite(PIN_LED_ORANGE, LOW);
      Serial.println(F("=== Fin de l'exercice ==="));
      Serial.print(F("Bilan : ")); Serial.print(nbCorrectes);
      Serial.print(F(" correctes, ")); Serial.print(nbACorriger);
      Serial.println(F(" a corriger"));
    }
  }
  etatBoutonPrecedent = etatBouton;

  if (!exerciceEnCours) return;

  // Lecture a 50 Hz
  if (millis() - dernierEchantillon >= PERIODE_MS) {
    dernierEchantillon = millis();
    float v[6];
    lireMPU(v);
    ajouterEchantillon(v);
    if (nbEchantillons >= TAILLE_FENETRE) {
      traiterFenetre();
      reinitialiserFenetre();
    }
  }
}
