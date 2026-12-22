/*
	QR - QR decomposition of a matrix
*/
#include <complex.h>
typedef float  _Complex scomplex_t;
typedef double _Complex dcomplex_t;
#ifdef USE_MKL
#define MKL_Complex8  scomplex_t
#define MKL_Complex16 dcomplex_t
#include "mkl.h"
#endif
int tsqr_inplace_nblocks(const int m, const int n, const int itemsize, int block_rows);
// Single precision version
int sqr(float *Q, float *R, float *A, const int m, const int n);
int stsqr(float *Qi, float *R, float *Ai, const int m, const int n);
int stsqr_inplace(float *Ai, float *R, const int m, const int n, const int block_rows);
int sqr_streaming(float *Qi, float *B, float *Y, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int slocal_qr_streaming(float *Qi, float *B, float *Y, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int srandomized_qr(float *Qi, float *B, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int slocal_randomized_qr(float *Qi, float *B, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int sinit_randomized_qr(float *Qi, float *B, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int supdate_randomized_qr(float *Q2, float *B2, float *Q1, float *B1, float *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed);
// Double precision version
int dqr(double *Q, double *R, double *A, const int m, const int n);
int dtsqr(double *Qi, double *R, double *Ai, const int m, const int n);
int dtsqr_inplace(double *Ai, double *R, const int m, const int n, const int block_rows);
int drandomized_qr(double *Qi, double *B, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int dlocal_randomized_qr(double *Qi, double *B, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int dinit_randomized_qr(double *Qi, double *B, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int dupdate_randomized_qr(double *Q2, double *B2, double *Q1, double *B1, double *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed);
// Single complex version
int cqr(scomplex_t *Q, scomplex_t *R, scomplex_t *A, const int m, const int n);
int ctsqr(scomplex_t *Qi, scomplex_t *R, scomplex_t *Ai, const int m, const int n);
int ctsqr_inplace(scomplex_t *Ai, scomplex_t *R, const int m, const int n, const int block_rows);
// Double complex version
int zqr(dcomplex_t *Q, dcomplex_t *R, dcomplex_t *A, const int m, const int n);
int ztsqr(dcomplex_t *Qi, dcomplex_t *R, dcomplex_t *Ai, const int m, const int n);
<<<<<<< HEAD
int ztsqr_inplace(dcomplex_t *Ai, dcomplex_t *R, const int m, const int n, const int block_rows);
=======
// Complex randomized versions
int cqr_streaming(scomplex_t *Qi, scomplex_t *B, scomplex_t *Y, scomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int clocal_qr_streaming(scomplex_t *Qi, scomplex_t *B, scomplex_t *Y, scomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int crandomized_qr(scomplex_t *Qi, scomplex_t *B, scomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int clocal_randomized_qr(scomplex_t *Qi, scomplex_t *B, scomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int cinit_randomized_qr(scomplex_t *Qi, scomplex_t *B, scomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int cupdate_randomized_qr(scomplex_t *Q2, scomplex_t *B2, scomplex_t *Q1, scomplex_t *B1, scomplex_t *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed);
int zqr_streaming(dcomplex_t *Qi, dcomplex_t *B, dcomplex_t *Y, dcomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int zlocal_qr_streaming(dcomplex_t *Qi, dcomplex_t *B, dcomplex_t *Y, dcomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int zrandomized_qr(dcomplex_t *Qi, dcomplex_t *B, dcomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int zlocal_randomized_qr(dcomplex_t *Qi, dcomplex_t *B, dcomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int zinit_randomized_qr(dcomplex_t *Qi, dcomplex_t *B, dcomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed);
int zupdate_randomized_qr(dcomplex_t *Q2, dcomplex_t *B2, dcomplex_t *Q1, dcomplex_t *B1, dcomplex_t *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed);
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
