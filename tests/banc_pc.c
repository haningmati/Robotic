/* Banc de test sur PC : rejoue des flux bruts dans le code de la carte et écrit ce qu'elle calcule.
 * Compilation : gcc -O2 -std=c99 -I arduino/movewise tests/banc_pc.c -lm -o tests/banc_pc
 * Usage       : tests/banc_pc tests/flux_test.bin tests/sortie_c.txt                                   */
#include <stdio.h>
#include <stdlib.h>
#include "movewise_core.h"

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: banc_pc flux.bin sortie.txt\n"); return 1; }
  FILE *f = fopen(argv[1], "rb"), *s = fopen(argv[2], "w");
  if (!f || !s) { fprintf(stderr, "fichier introuvable\n"); return 1; }
  int32_t n; int numero = 0;
  while (fread(&n, 4, 1, f) == 1) {
    int16_t *brut = malloc((size_t)n * 12);
    if (fread(brut, 12, (size_t)n, f) != (size_t)n) return 2;
    Chaine c; chaine_init(&c);
    for (int32_t k = 0; k < n; k++) {
      uint8_t ev = chaine_pas(&c, &brut[6 * k]);
      if (ev & EV_FIN_REPETITION) fprintf(s, "R %d %ld %.6f %.6f %.6f %.6f\n", numero, (long)k, c.A, c.T, c.r, c.e_mj);
      if (ev & EV_FENETRE) {
        float fb[24], fc[10], cb, cc; int32_t zb[N_CLASSES], zc[N_CLASSES];
        descripteurs_b(&c, fb); descripteurs_c(&c, fc);
        uint8_t kb = mlp_int8(&MODELE_B, fb, &cb, zb), kc = mlp_int8(&MODELE_C, fc, &cc, zc);
        fprintf(s, "F %d %ld %u %.5f %u %.5f", numero, (long)k, kb, cb, kc, cc);
        for (int i = 0; i < 24; i++) fprintf(s, " %.7g", fb[i]);
        for (int i = 0; i < 10; i++) fprintf(s, " %.7g", fc[i]);
        fprintf(s, " %.4f %u\n", c.theta, regles(fc));
      }
      chaine_bloc_suivant(&c);
    }
    free(brut); numero++;
  }
  fclose(f); fclose(s);
  return 0;
}
