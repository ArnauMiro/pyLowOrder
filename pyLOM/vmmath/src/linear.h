/*
    Linear operator
*/
#include <complex.h>
#include <stdbool.h>
typedef float _Complex scomplex_t;
typedef double _Complex dcomplex_t;
#ifdef USE_MKL
#define MKL_Complex8 scomplex_t
#define MKL_Complex16 dcomplex_t
#include "mkl.h"
#endif
// Single precision
void sconcatenate(float *Y, float *Z, float **X, int *n_list, const int n_matrix, const int m, const int n_total, int remove_mean);
void sseparate(float *Y, float *Z, float *X, const int m, const int n, int remove_mean);
// Double precision
void dconcatenate(double *Y, double *Z, double **X, int *n_list, const int n_matrix, const int m, const int n_total, int remove_mean);
void dseparate(double *Y, double *Z, double *X, const int m, const int n, int remove_mean);
