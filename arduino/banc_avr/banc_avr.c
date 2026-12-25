/* Banc de mesure pour l'ATmega328P (le microcontrôleur de l'Arduino Uno), sans carte : compilé par avr-gcc et exécuté
 * dans le simulateur simavr, qui compte les cycles d'horloge exactement.
 *   -DVARIANTE=1 : réseau (B) IA seule ; -DVARIANTE=2 : réseau (C) IA + physique ; -DTAILLE : sans les données d'essai.
 * Mesures envoyées sur le port série simulé : durée d'un échantillon, des descripteurs, du réseau, pile utilisée.  */
#include <avr/io.h>
#include <avr/interrupt.h>
#include <avr/sleep.h>
#include <stdlib.h>
#include "movewise_core.h"
#ifndef TAILLE
#include "essai.h"                       /* généré : N_ESSAI échantillons bruts d'une personne de test (en Flash) */
#endif

static Chaine chaine;                    /* tout l'état de la chaîne : la seule grosse variable en RAM */
extern uint8_t __heap_start;             /* première adresse libre après les variables globales */

static void serie_car(char c) { while (!(UCSR0A & (1 << UDRE0))); UDR0 = c; }
static void serie_txt(const char *t) { while (*t) serie_car(*t++); }
static void serie_nb(long v) { char t[12]; ltoa(v, t, 10); serie_txt(t); }
static void ligne(const char *nom, long v) { serie_txt(nom); serie_car('='); serie_nb(v); serie_car('\n'); }

int main(void) {
  uint8_t *p; volatile uint8_t repere;
  for (p = &__heap_start; p < &repere - 32; p++) *p = 0xA5;          /* on « peint » la RAM libre pour mesurer la pile */
  UBRR0 = 8; UCSR0B = (1 << TXEN0);                                 /* port série 115200 bauds */
  TCCR1B = (1 << CS11);                                             /* minuterie 1 : un pas = 0,5 microseconde */
  chaine_init(&chaine);
  float f[24], conf; int32_t z[N_CLASSES]; uint8_t classe = 0;
#ifdef TAILLE
  int16_t brut[6];
  for (uint8_t i = 0; i < 6; i++) brut[i] = (int16_t)PINB * 97 + i;  /* données inconnues à la compilation */
  uint8_t ev = chaine_pas(&chaine, brut);
#if VARIANTE == 1
  descripteurs_b(&chaine, f); classe = mlp_int8(&MODELE_B, f, &conf, z);
#else
  descripteurs_c(&chaine, f); classe = mlp_int8(&MODELE_C, f, &conf, z);
#endif
  chaine_bloc_suivant(&chaine);
  PORTB = classe + ev;
#else
  uint32_t somme_pas = 0; uint16_t max_pas = 0, max_inf = 0, max_desc = 0, max_fin = 0; uint32_t somme_inf = 0, somme_desc = 0; uint16_t n_fen = 0, n_fin = 0;
  uint16_t signature = 0;
  for (uint16_t k = 0; k < N_ESSAI; k++) {
    int16_t brut[6];
    for (uint8_t i = 0; i < 6; i++) brut[i] = (int16_t)pgm_read_word(&ESSAI[k][i]);
    TCNT1 = 0; uint8_t ev = chaine_pas(&chaine, brut); uint16_t t = TCNT1;
    somme_pas += t; if (t > max_pas) max_pas = t;
    if (ev & EV_FIN_MONTEE) { n_fin++; if (t > max_fin) max_fin = t; }
    if (ev & EV_FENETRE) {
      TCNT1 = 0;
#if VARIANTE == 1
      descripteurs_b(&chaine, f);
#else
      descripteurs_c(&chaine, f);
#endif
      t = TCNT1; somme_desc += t; if (t > max_desc) max_desc = t;
      TCNT1 = 0;
#if VARIANTE == 1
      classe = mlp_int8(&MODELE_B, f, &conf, z);
#else
      classe = mlp_int8(&MODELE_C, f, &conf, z);
#endif
      t = TCNT1; somme_inf += t; if (t > max_inf) max_inf = t; n_fen++;
      signature = signature * 31 + classe;
    }
    chaine_bloc_suivant(&chaine);
  }
  uint16_t pile = 0;
  for (p = &__heap_start; p < (uint8_t *)RAMEND && *p == 0xA5; p++);  /* premier octet repeint = bas de la pile */
  pile = (uint16_t)((uint8_t *)RAMEND - p + 1);
  ligne("variante", VARIANTE); ligne("echantillons", N_ESSAI); ligne("fenetres", n_fen); ligne("fins_de_montee", n_fin);
  ligne("pas_moyen_us", somme_pas / N_ESSAI / 2); ligne("pas_max_us", max_pas / 2); ligne("pas_avec_fin_de_montee_max_us", max_fin / 2);
  ligne("descripteurs_moyen_us", somme_desc / n_fen / 2); ligne("descripteurs_max_us", max_desc / 2);
  ligne("reseau_moyen_us", somme_inf / n_fen / 2); ligne("reseau_max_us", max_inf / 2);
  ligne("pile_octets", pile); ligne("signature_classes", signature); ligne("repetitions", chaine.nb_reps);
#endif
  cli(); sleep_cpu();                                               /* fin : le simulateur s'arrête */
  return 0;
}
