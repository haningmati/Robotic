/* MoveWise Coach — cœur embarqué (C portable : Arduino Uno / ATmega328P, ou PC pour les tests).
 *
 * Ce fichier fait, échantillon par échantillon, EXACTEMENT ce que fait movewise/chaine.py en Python
 * (mêmes noms, mêmes calculs, même ordre). Le test « C = Python » (tests/test_c_python.py) le vérifie.
 *
 *   1. filtre complémentaire : gravité + gyroscope -> angle du bras theta ;
 *   2. machine à états repos / montée / descente avec hystérésis -> A, T, r, e_mj ;
 *   3. statistiques de la fenêtre de 2 s calculées en flux (deux blocs de 1 s, aucun échantillon stocké) ;
 *   4. réseau de neurones en entiers 8 bits (poids dans model.h, rangés en mémoire Flash).
 */
#ifndef MOVEWISE_CORE_H
#define MOVEWISE_CORE_H
#include <stdint.h>
#include <math.h>
#ifdef __AVR__
  #include <avr/pgmspace.h>
#else                                   /* sur PC : pas de mémoire Flash séparée */
  #define PROGMEM
  #define pgm_read_byte(p)  (*(const uint8_t *)(p))
  #define pgm_read_dword(p) (*(const uint32_t *)(p))
  #define pgm_read_float(p) (*(const float *)(p))
#endif
#include "model.h"                      /* généré par 3_modele_final.py : poids int8 et constantes */

#define FE_HZ            50
#define DT               0.02f
#define FENETRE          100
#define PAS              50
#define ACC_LSB_PAR_G    8192.0f        /* MPU-6050 réglé sur +-4 g */
#define GYR_LSB_PAR_DPS  65.5f          /* MPU-6050 réglé sur +-500 deg/s */
#define SEUIL_DEPART_DEG 12.0f
#define SEUIL_RETOUR_DEG 7.0f
#define SEUIL_PIC_DEG    6.0f
#define N_TAMPON         48
#define PRE_HISTORIQUE   16
#define PAS_TAMPON_DEG   0.75f
#define N_CALIBRATION    50
#define ALPHA            (DT / (0.5f + DT))
#define S10              0.2476f        /* un geste lisse atteint 10 % de son amplitude à 24,76 % de sa durée */
#define PART_10_90       0.5048f        /* ... et met 50,48 % de sa durée pour aller de 10 % à 90 % */
#define RAD2DEG          57.29578f

enum { E_REPOS = 0, E_MONTEE = 1, E_DESCENTE = 2 };
enum { EV_FIN_MONTEE = 1, EV_FIN_REPETITION = 2, EV_FENETRE = 4 };

typedef struct {                        /* statistiques d'un bloc de 50 échantillons (1 s) : 125 octets */
  int32_t somme[6]; int64_t carre[6]; int16_t mini[6], maxi[6];
  float s_theta, c_theta, max_theta, c_vit, c_hors, s_norme, c_norme; uint8_t n;
} Bloc;

typedef struct {
  uint32_t k, k_depart, k_max, k_fin;
  float biais[3]; int32_t cal_acc[3], cal_gyr[3]; int16_t cal_min[3], cal_max[3]; uint8_t cal_n, pret;
  float u[3], theta, theta_prec, vitesse, repos, norme;
  float theta_max, vit_max, A, T, r, e_mj;
  uint8_t etat, montee_finie, rep_active, a_fini;
  uint8_t tampon[N_TAMPON], n_tampon, decimation, compteur_dec;
  Bloc blocs[2]; uint8_t i_bloc, blocs_pleins;
  uint16_t nb_reps;
} Chaine;

static void bloc_vider(Bloc *b) {
  for (uint8_t i = 0; i < 6; i++) { b->somme[i] = 0; b->carre[i] = 0; b->mini[i] = 32767; b->maxi[i] = -32768; }
  b->s_theta = b->c_theta = b->c_vit = b->c_hors = b->s_norme = b->c_norme = 0.0f; b->max_theta = -1000.0f; b->n = 0;
}

static void calibration_vider(Chaine *c) {
  for (uint8_t i = 0; i < 3; i++) { c->cal_acc[i] = 0; c->cal_gyr[i] = 0; c->cal_min[i] = 32767; c->cal_max[i] = -32768; }
  c->cal_n = 0;
}

static void chaine_init(Chaine *c) {
  c->k = c->k_depart = c->k_max = c->k_fin = 0; c->a_fini = 0;
  c->biais[0] = c->biais[1] = c->biais[2] = 0.0f; calibration_vider(c); c->pret = 0;
  c->u[0] = 0.0f; c->u[1] = 1.0f; c->u[2] = 0.0f;
  c->theta = c->theta_prec = c->vitesse = c->repos = c->norme = 0.0f;
  c->theta_max = c->vit_max = c->A = c->T = c->r = c->e_mj = 0.0f;
  c->etat = E_REPOS; c->montee_finie = 0; c->rep_active = 0;
  c->n_tampon = 0; c->decimation = 2; c->compteur_dec = 0;
  bloc_vider(&c->blocs[0]); bloc_vider(&c->blocs[1]); c->i_bloc = 0; c->blocs_pleins = 0; c->nb_reps = 0;
}

/* 1. Filtre complémentaire : met à jour u (direction « vers le haut » vue par le capteur) et renvoie l'angle (degrés). */
static float filtre(Chaine *c, float ax, float ay, float az, float gx, float gy, float gz) {
  float *u = c->u;
  float px = u[0] - (gy * u[2] - gz * u[1]) * DT;      /* gyroscope : du/dt = -w x u */
  float py = u[1] - (gz * u[0] - gx * u[2]) * DT;
  float pz = u[2] - (gx * u[1] - gy * u[0]) * DT;
  float norme = sqrtf(ax * ax + ay * ay + az * az);    /* en g : 1 si le capteur ne fait que peser */
  if (norme > 0.05f) {                                 /* accéléromètre : confiance réduite si le bras accélère */
    float a = (norme > 0.85f && norme < 1.15f) ? ALPHA : ALPHA * 0.125f;
    px += a * (ax / norme - px); py += a * (ay / norme - py); pz += a * (az / norme - pz);
  }
  float n = sqrtf(px * px + py * py + pz * pz);
  u[0] = px / n; u[1] = py / n; u[2] = pz / n;
  float cs = -u[0];                                    /* cos(theta) = -u_x */
  if (cs > 1.0f) cs = 1.0f; else if (cs < -1.0f) cs = -1.0f;
  c->norme = norme;
  return acosf(cs) * RAD2DEG;
}

/* 2. Tampon de la montée : un octet par point (0,75 degré), dilué par 2 quand il est plein. */
static void tampon_ajouter(Chaine *c, float theta) {
  int16_t q = (int16_t)(theta / PAS_TAMPON_DEG + 0.5f);
  if (q < 0) q = 0; else if (q > 255) q = 255;
  if (c->etat == E_REPOS) {                            /* au repos : seulement les derniers points */
    if (c->n_tampon == PRE_HISTORIQUE) {
      for (uint8_t i = 0; i < PRE_HISTORIQUE - 1; i++) c->tampon[i] = c->tampon[i + 1];
      c->tampon[PRE_HISTORIQUE - 1] = (uint8_t)q;
    } else c->tampon[c->n_tampon++] = (uint8_t)q;
  } else {
    if (c->n_tampon == N_TAMPON) {
      for (uint8_t i = 0; i < N_TAMPON / 2; i++) c->tampon[i] = c->tampon[2 * i];
      c->n_tampon = N_TAMPON / 2; c->decimation *= 2;
    }
    c->tampon[c->n_tampon++] = (uint8_t)q;
  }
}

static float instant_passage(const Chaine *c, uint8_t i, float niveau, float inv, float base, float dt) {
  if (i == 0) return 0.0f;
  float u0 = c->tampon[i - 1] * inv - base, u1 = c->tampon[i] * inv - base;
  return ((float)(i - 1) + ((u1 > u0) ? (niveau - u0) / (u1 - u0) : 1.0f)) * dt;
}

/* Fin de montée : amplitude A, durée T (entre 10 % et 90 %), rapport r, écart e_mj au geste lisse (jerk minimal). */
static void indicateurs(Chaine *c) {
  c->A = c->theta_max - c->repos; c->T = c->r = c->e_mj = 0.0f;
  if (c->A < 1.0f || c->n_tampon < 4) return;
  float dt = (float)c->decimation * DT;
  float inv = PAS_TAMPON_DEG / c->A, base = c->repos / c->A, u_max = -10.0f;
  int8_t i10 = -1, i90 = -1; uint8_t i_max = 0;
  for (uint8_t i = 0; i < c->n_tampon; i++) {
    float ui = c->tampon[i] * inv - base;
    if (i10 < 0 && ui >= 0.10f) i10 = (int8_t)i;
    if (i90 < 0 && ui >= 0.90f) i90 = (int8_t)i;
    if (ui > u_max) { u_max = ui; i_max = i; }
  }
  if (i10 < 0 || i90 <= i10) return;
  float t10 = instant_passage(c, (uint8_t)i10, 0.10f, inv, base, dt);
  float t90 = instant_passage(c, (uint8_t)i90, 0.90f, inv, base, dt);
  c->T = (t90 - t10) / PART_10_90;
  if (c->T <= 0.0f) { c->T = 0.0f; return; }
  float t0 = t10 - S10 * c->T;
  c->r = c->vit_max * c->T / c->A;
  float somme = 0.0f; uint8_t n = 0;
  for (uint8_t i = 0; i <= i_max; i++) {
    float s = ((float)i * dt - t0) / c->T;
    if (s >= 0.0f && s <= 1.0f) {
      float e = c->tampon[i] * inv - base - s * s * s * (10.0f + s * (6.0f * s - 15.0f));
      somme += e * e; n++;
    }
  }
  if (n >= 3) c->e_mj = sqrtf(somme / n);
}

/* 3. Un échantillon brut du MPU-6050 (ax, ay, az, gx, gy, gz en LSB). Renvoie les événements (EV_...). */
static uint8_t chaine_pas(Chaine *c, const int16_t brut[6]) {
  uint8_t sortie = 0;
  if (!c->pret) {                                       /* calibration : 1 s sans bouger */
    for (uint8_t i = 0; i < 3; i++) {
      c->cal_acc[i] += brut[i]; c->cal_gyr[i] += brut[3 + i];
      if (brut[3 + i] < c->cal_min[i]) c->cal_min[i] = brut[3 + i];
      if (brut[3 + i] > c->cal_max[i]) c->cal_max[i] = brut[3 + i];
    }
    if (++c->cal_n == N_CALIBRATION) {
      int32_t etendue = 0;
      for (uint8_t i = 0; i < 3; i++) { int32_t e = (int32_t)c->cal_max[i] - c->cal_min[i]; if (e > etendue) etendue = e; }
      if ((float)etendue > 12.0f * GYR_LSB_PAR_DPS) calibration_vider(c);        /* le bras a bougé : on recommence */
      else {
        float n = sqrtf((float)c->cal_acc[0] * c->cal_acc[0] + (float)c->cal_acc[1] * c->cal_acc[1] + (float)c->cal_acc[2] * c->cal_acc[2]);
        for (uint8_t i = 0; i < 3; i++) { c->biais[i] = (float)c->cal_gyr[i] / N_CALIBRATION; c->u[i] = (float)c->cal_acc[i] / n; }
        float cs = -c->u[0]; if (cs > 1.0f) cs = 1.0f; else if (cs < -1.0f) cs = -1.0f;
        c->theta = c->theta_prec = c->repos = acosf(cs) * RAD2DEG; c->pret = 1;
      }
    }
    c->k++;
    return 0;
  }
  const float k_rad = 3.14159265f / (180.0f * GYR_LSB_PAR_DPS);
  float ax = brut[0] / ACC_LSB_PAR_G, ay = brut[1] / ACC_LSB_PAR_G, az = brut[2] / ACC_LSB_PAR_G;
  float gx = (brut[3] - c->biais[0]) * k_rad, gy = (brut[4] - c->biais[1]) * k_rad, gz = (brut[5] - c->biais[2]) * k_rad;
  c->theta = filtre(c, ax, ay, az, gx, gy, gz);
  c->vitesse = 0.6f * c->vitesse + 0.4f * (c->theta - c->theta_prec) / DT;
  c->theta_prec = c->theta;
  float w2 = (gx * gx + gy * gy + gz * gz) * (RAD2DEG * RAD2DEG);
  float hors2 = w2 - c->vitesse * c->vitesse;           /* ce qui tourne sans changer l'angle */
  if (hors2 < 0.0f) hors2 = 0.0f;
  float ecart = c->theta - c->repos;
  /* ---- machine à états */
  if (c->etat == E_REPOS) {
    if (ecart > SEUIL_DEPART_DEG) {
      c->etat = E_MONTEE; c->k_depart = c->k; c->theta_max = c->theta; c->k_max = c->k;
      c->vit_max = c->vitesse; c->montee_finie = 0; c->rep_active = 1;
      c->A = ecart; c->T = c->r = c->e_mj = 0.0f; c->decimation = 2; c->compteur_dec = 0;
    } else if (ecart < -3.0f) c->repos += ecart * (DT / 0.2f);            /* bras plus bas que le « repos » : on corrige vite */
    else if (c->vitesse > -4.0f && c->vitesse < 4.0f) c->repos += ecart * (DT / 1.5f);   /* bras calme : suivi lent */
  } else if (c->etat == E_MONTEE) {
    if (c->theta > c->theta_max) { c->theta_max = c->theta; c->k_max = c->k; }
    if (c->vitesse > c->vit_max) c->vit_max = c->vitesse;
    c->A = c->theta_max - c->repos;
    c->T = (float)(c->k - c->k_depart) * DT;
    if (c->theta < c->theta_max - SEUIL_PIC_DEG || (float)(c->k - c->k_max) * DT > 0.4f) {
      indicateurs(c); c->montee_finie = 1; c->etat = E_DESCENTE; sortie |= EV_FIN_MONTEE;
    }
  } else {
    if (c->theta > c->theta_max) { c->theta_max = c->theta; c->A = c->theta_max - c->repos; }
  }
  if (c->etat != E_REPOS) {
    if (ecart < SEUIL_RETOUR_DEG) {                     /* retour au repos : répétition terminée */
      if (!c->montee_finie) { indicateurs(c); c->montee_finie = 1; }
      c->etat = E_REPOS; c->k_fin = c->k; c->a_fini = 1; c->nb_reps++; sortie |= EV_FIN_REPETITION; c->n_tampon = 0;
    } else if ((float)(c->k - c->k_depart) * DT > 12.0f) {   /* geste interminable : nouvelle posture de repos */
      c->etat = E_REPOS; c->repos = c->theta; c->k_fin = c->k; c->a_fini = 1; c->rep_active = 0; c->n_tampon = 0;
      c->A = c->T = c->r = c->e_mj = 0.0f; c->montee_finie = 0;
    }
  }
  if (c->etat != E_DESCENTE) {                          /* tampon de la montée : un point sur `decimation` */
    if (++c->compteur_dec >= c->decimation) { c->compteur_dec = 0; tampon_ajouter(c, c->theta); }
  }
  /* ---- statistiques du bloc en cours */
  Bloc *b = &c->blocs[c->i_bloc];
  for (uint8_t i = 0; i < 6; i++) {
    int16_t v = brut[i]; b->somme[i] += v; b->carre[i] += (int32_t)v * v;
    if (v < b->mini[i]) b->mini[i] = v;
    if (v > b->maxi[i]) b->maxi[i] = v;
  }
  b->s_theta += c->theta; b->c_theta += c->theta * c->theta;
  if (ecart > b->max_theta) b->max_theta = ecart;
  b->c_vit += c->vitesse * c->vitesse; b->c_hors += hors2; b->s_norme += c->norme; b->c_norme += c->norme * c->norme; b->n++;
  c->k++;
  if (b->n == PAS) {                                    /* fin de bloc = fin de fenêtre (toutes les secondes) */
    if (c->blocs_pleins < 2) c->blocs_pleins++;
    if (c->blocs_pleins >= 2) sortie |= EV_FENETRE;
  }
  return sortie;
}

/* À appeler après avoir utilisé la fenêtre (quand chaine_pas a renvoyé EV_FENETRE ou qu'un bloc est plein). */
static void chaine_bloc_suivant(Chaine *c) {
  if (c->blocs[c->i_bloc].n != PAS) return;
  if (c->etat == E_REPOS && c->a_fini && c->k - c->k_fin >= FENETRE && c->rep_active) {
    c->rep_active = 0; c->A = c->T = c->r = c->e_mj = 0.0f; c->montee_finie = 0;
  }
  c->i_bloc ^= 1; bloc_vider(&c->blocs[c->i_bloc]);
}

/* 4. Descripteurs. (B) : les 24 statistiques du cahier, en g et en deg/s. */
static void descripteurs_b(const Chaine *c, float f[24]) {
  const Bloc *b0 = &c->blocs[0], *b1 = &c->blocs[1];
  int32_t n = (int32_t)b0->n + b1->n;
  for (uint8_t i = 0; i < 6; i++) {
    float ech = (i < 3) ? 1.0f / ACC_LSB_PAR_G : 1.0f / GYR_LSB_PAR_DPS;
    int32_t somme = b0->somme[i] + b1->somme[i];
    int64_t num = (int64_t)n * (b0->carre[i] + b1->carre[i]) - (int64_t)somme * somme;   /* variance exacte en entiers */
    f[4 * i] = (float)somme / n * ech;
    f[4 * i + 1] = sqrtf((float)num / ((float)n * n)) * ech;
    f[4 * i + 2] = (float)((b0->mini[i] < b1->mini[i]) ? b0->mini[i] : b1->mini[i]) * ech;
    f[4 * i + 3] = (float)((b0->maxi[i] > b1->maxi[i]) ? b0->maxi[i] : b1->maxi[i]) * ech;
  }
}

/* (C) : indicateurs physiques de la répétition en cours + quelques statistiques de la fenêtre. */
static void descripteurs_c(const Chaine *c, float f[10]) {
  const Bloc *b0 = &c->blocs[0], *b1 = &c->blocs[1];
  float n = (float)(b0->n + b1->n);
  float moy = (b0->s_theta + b1->s_theta) / n, var = (b0->c_theta + b1->c_theta) / n - moy * moy;
  float mn = (b0->s_norme + b1->s_norme) / n, vn = (b0->c_norme + b1->c_norme) / n - mn * mn;
  uint8_t actif = c->rep_active;
  f[0] = actif ? (c->A < 180.0f ? c->A : 180.0f) : 0.0f;
  f[1] = actif ? (c->T < 6.0f ? c->T : 6.0f) : 0.0f;
  f[2] = actif ? (c->r < 6.0f ? c->r : 6.0f) : 0.0f;
  f[3] = actif ? (c->e_mj < 1.0f ? c->e_mj : 1.0f) : 0.0f;
  f[4] = actif ? (float)c->montee_finie : 0.0f;
  f[5] = (b0->max_theta > b1->max_theta) ? b0->max_theta : b1->max_theta;
  f[6] = sqrtf(var > 0.0f ? var : 0.0f);
  f[7] = sqrtf((b0->c_vit + b1->c_vit) / n);
  f[8] = sqrtf((b0->c_hors + b1->c_hors) / n);
  f[9] = sqrtf(vn > 0.0f ? vn : 0.0f);
}

/* 5. Réseau de neurones en entiers 8 bits : n entrées -> 16 neurones (ReLU) -> 5 classes.
 *    Les poids sont lus dans la mémoire Flash ; seuls 2 petits tableaux (entrées et couche cachée) sont en RAM. */
typedef struct {
  uint8_t n_entrees; const float *mu, *k_entree; const int8_t *W1; const int32_t *b1; int32_t m1; uint8_t d1;
  const int8_t *W2; const int32_t *b2; float s_sortie;
} Modele;

static uint8_t mlp_int8(const Modele *m, const float *f, float *confiance, int32_t z[N_CLASSES]) {
  int8_t xq[N_ENTREES_MAX], h[N_CACHES];
  for (uint8_t i = 0; i < m->n_entrees; i++) {          /* normalisation + codage sur 8 bits */
    float x = floorf((f[i] - pgm_read_float(&m->mu[i])) * pgm_read_float(&m->k_entree[i]) + 0.5f);
    xq[i] = (x > 127.0f) ? 127 : ((x < -127.0f) ? -127 : (int8_t)x);
  }
  for (uint8_t j = 0; j < N_CACHES; j++) {              /* couche cachée : accumulateur 32 bits, ReLU, remise à l'échelle */
    int32_t acc = (int32_t)pgm_read_dword(&m->b1[j]);
    for (uint8_t i = 0; i < m->n_entrees; i++) acc += (int16_t)xq[i] * (int8_t)pgm_read_byte(&m->W1[(uint16_t)i * N_CACHES + j]);
    if (acc <= 0) h[j] = 0;
    else { acc = (acc * m->m1 + ((int32_t)1 << (m->d1 - 1))) >> m->d1; h[j] = (acc > 127) ? 127 : (int8_t)acc; }
  }
  uint8_t classe = 0;
  for (uint8_t k = 0; k < N_CLASSES; k++) {             /* sortie : scores entiers */
    int32_t acc = (int32_t)pgm_read_dword(&m->b2[k]);
    for (uint8_t j = 0; j < N_CACHES; j++) acc += (int16_t)h[j] * (int8_t)pgm_read_byte(&m->W2[(uint16_t)j * N_CLASSES + k]);
    z[k] = acc; if (acc > z[classe]) classe = k;
  }
  float somme = 0.0f;                                   /* confiance = probabilité de la classe gagnante */
  for (uint8_t k = 0; k < N_CLASSES; k++) somme += expf((float)(z[k] - z[classe]) * m->s_sortie);
  *confiance = 1.0f / somme;
  if (*confiance < SEUIL_CONFIANCE) classe = CLASSE_AUTRE;   /* règle du cahier : confiance trop faible -> AUTRE */
  return classe;
}

/* (A) Règles seules, sur les descripteurs (C) : REPOS si rien ne bouge, AUTRE si ça tourne hors du plan du geste,
 *     puis les deux seuils du guide : AMPLITUDE_INSUFFISANTE si A < A_min, TROP_RAPIDE si T < T_min. */
static uint8_t regles(const float f[10]) {
  uint8_t y = 0;                                        /* CORRECTE par défaut */
  if (f[4] > 0.5f) y = (f[0] < A_MIN_DEG) ? 1 : ((f[1] < T_MIN_S) ? 2 : 0);
  if (f[8] > K_HORS_PLAN * f[7] && f[8] > V_AUTRE_DPS) y = CLASSE_AUTRE;
  if (f[0] <= 0.0f && f[8] > V_AUTRE_DPS) y = CLASSE_AUTRE;
  if (f[5] < SEUIL_ACTIVITE_DEG && f[8] <= V_AUTRE_DPS) y = 3;   /* REPOS */
  return y;
}

static const Modele MODELE_B = {24, B_MU, B_K, B_W1, B_B1, B_M1, B_D1, B_W2, B_B2, B_S_SORTIE};   /* (B) IA seule */
static const Modele MODELE_C = {10, C_MU, C_K, C_W1, C_B1, C_M1, C_D1, C_W2, C_B2, C_S_SORTIE};   /* (C) IA + physique */
#endif
