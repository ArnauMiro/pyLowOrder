/*
	Vector and matrix math operations
*/
#include <complex.h>
typedef float  _Complex scomplex_t;
typedef double _Complex dcomplex_t;
#ifdef USE_MKL
#define MKL_Complex8  scomplex_t
#define MKL_Complex16 dcomplex_t
#include "mkl.h"
#endif
// Float version
void   stranspose(float *A, float *B, const int m, const int n);
float  svector_sum(float *v, int start, int n);
float  svector_norm(float *v, int start, int n);
float  svector_mean(float *v, int start, int n);
void   svector_abs(float *out, const float *v, const int n);
void   cvector_abs(float *out, const scomplex_t *v, const int n);
void   sreorder(float *A, int m, int n, int N);
void   smatmult(float *C, float *A, float *B, const int m, const int n, const int k, const char *TA, const char *TB);
void   smatmul(float *C, float *A, float *B, const int m, const int n, const int k);
void   smatmulp(float *C, float *A, float *B, const int m, const int n, const int k);
void   svecmat(float *v, float *A, const int m, const int n);
void   svecmatT(float *v, float *A, const int m, const int n);
int    sinv(float *A, int m, int n);
int    sinverse(float *A, int N, char *UoL);
int    scholesky(float *A, int N);
void   ssort(float *v, int *index, int n);
void   sargsort(float *v, int *index, int n);
void   sflip(float *out, float *A, const int m, const int n);
void   srandom_matrix(float *A, int m, int n, unsigned int seed);
void   seuclidean_d(float *D, float *X, const int m, const int n);
void   sdiag(float *A, float *B, const int m);
void   sdiag2(float *A, float *B, const int m);
// Double version
void   dtranspose(double *A, double *B, const int m, const int n);
double dvector_sum(double *v, int start, int n);
double dvector_norm(double *v, int start, int n);
double dvector_mean(double *v, int start, int n);
void   dvector_abs(double *out, const double *v, const int n);
void   zvector_abs(double *out, const dcomplex_t *v, const int n);
void   dreorder(double *A, int m, int n, int N);
void   dmatmult(double *C, double *A, double *B, const int m, const int n, const int k, const char *TA, const char *TB);
void   dmatmul(double *C, double *A, double *B, const int m, const int n, const int k);
void   dmatmulp(double *C, double *A, double *B, const int m, const int n, const int k);
void   dvecmat(double *v, double *A, const int m, const int n);
void   dvecmatT(double *v, double *A, const int m, const int n);
int    dinv(double *A, int m, int n);
int    dinverse(double *A, int N, char *UoL);
int    dcholesky(double *A, int N);
void   dsort(double *v, int *index, int n);
void   dargsort(double *v, int *index, int n);
void   dflip(double *out, double *A, const int m, const int n);
void   drandom_matrix(double *A, int m, int n, unsigned int seed);
void   deuclidean_d(double *D, double *X, const int m, const int n);
void   ddiag(double *A, double *B, const int m);
void   ddiag2(double *A, double *B, const int m);
// Float complex version
void   ctranspose(scomplex_t *A, scomplex_t *B, const int m, const int n);
scomplex_t cvector_sum(scomplex_t *v, int start, int n);
float  cvector_norm(scomplex_t *v, int start, int n);
scomplex_t cvector_mean(scomplex_t *v, int start, int n);
void   cmatmult(scomplex_t *C, scomplex_t *A, scomplex_t *B, const int m, const int n, const int k, const char *TA, const char *TB);
void   cmatmul(scomplex_t *C, scomplex_t *A, scomplex_t *B, const int m, const int n, const int k);
void   cmatmulp(scomplex_t *C, scomplex_t *A, scomplex_t *B, const int m, const int n, const int k);
void   cvecmat(scomplex_t *v, scomplex_t *A, const int m, const int n);
void   cvecmatT(scomplex_t *v, scomplex_t *A, const int m, const int n);
int    cinv(scomplex_t *A, int m, int n);
int    cinverse(scomplex_t *A, int N, char *UoL);
int    ceigen(float *real, float *imag, scomplex_t *vecs, float *A, const int m, const int n);
int    ceigen_cplx(float *real, float *imag, scomplex_t *vecs, scomplex_t *A, const int m, const int n);
int    ccholesky(scomplex_t *A, int N);
void   cvandermonde(scomplex_t *Vand, float *real, float *imag, int m, int n);
void   cvandermondeTime(scomplex_t *Vand, float *real, float *imag, int m, int n, float *t);
void   csort(scomplex_t *v, int *index, int n);
void   cargsort(scomplex_t *v, int *index, int n);
void   cflip(scomplex_t *out, scomplex_t *A, const int m, const int n);
void   crandom_matrix(scomplex_t *A, int m, int n, unsigned int seed);
void   cconj(scomplex_t *A, scomplex_t *B, int m, int n);
void   cdagger(scomplex_t *A, scomplex_t *B, int m, int n);
void   cdiag(scomplex_t *A, scomplex_t *B, const int m);
void   cdiag2(scomplex_t *A, scomplex_t *B, const int m);
// Double complex version
void   ztranspose(dcomplex_t *A, dcomplex_t *B, const int m, const int n);
dcomplex_t zvector_sum(dcomplex_t *v, int start, int n);
double zvector_norm(dcomplex_t *v, int start, int n);
dcomplex_t zvector_mean(dcomplex_t *v, int start, int n);
void   zmatmult(dcomplex_t *C, dcomplex_t *A, dcomplex_t *B, const int m, const int n, const int k, const char *TA, const char *TB);
void   zmatmul(dcomplex_t *C, dcomplex_t *A, dcomplex_t *B, const int m, const int n, const int k);
void   zmatmulp(dcomplex_t *C, dcomplex_t *A, dcomplex_t *B, const int m, const int n, const int k);
void   zvecmat(dcomplex_t *v, dcomplex_t *A, const int m, const int n);
void   zvecmatT(dcomplex_t *v, dcomplex_t *A, const int m, const int n);
int    zinv(dcomplex_t *A, int m, int n);
int    zinverse(dcomplex_t *A, int N, char *UoL);
int    zeigen(double *real, double *imag, dcomplex_t *vecs, double *A, const int m, const int n);
int    zeigen_cplx(double *real, double *imag, dcomplex_t *vecs, dcomplex_t *A, const int m, const int n);
int    zcholesky(dcomplex_t *A, int N);
void   zvandermonde(dcomplex_t *Vand, double *real, double *imag, int m, int n);
void   zvandermondeTime(dcomplex_t *Vand, double *real, double *imag, int m, int n, double *t);
void   zsort(dcomplex_t *v, int *index, int n);
void   zargsort(dcomplex_t *v, int *index, int n);
void   zflip(dcomplex_t *out, dcomplex_t *A, const int m, const int n);
void   zrandom_matrix(dcomplex_t *A, int m, int n, unsigned int seed);
void   zconj(dcomplex_t *A, dcomplex_t *B, int m, int n);
void   zdagger(dcomplex_t *A, dcomplex_t *B, int m, int n);
void   zdiag(dcomplex_t *A, dcomplex_t *B, const int m);
void   zdiag2(dcomplex_t *A, dcomplex_t *B, const int m);