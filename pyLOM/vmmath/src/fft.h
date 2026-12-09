/*
	FFT - Fast fourier transform and power density distribution
*/
#include <complex.h>
typedef float  _Complex scomplex_t;
typedef double _Complex dcomplex_t;
#ifdef USE_MKL
	#define MKL_Complex8  scomplex_t
	#define MKL_Complex16 dcomplex_t
#include "mkl.h"
#endif
// Single precision
void shammwin(float *out, const int N);
void sfft1D(scomplex_t *out, float *y, const int n);
void sfft1D_many(scomplex_t *out, float *y, const int n, const int howmany);
void cifft1D_many(scomplex_t *out, scomplex_t *y, const int n, const int howmany);
void sfft(float *psd, float *y, const float dt, const int n);
void snfft(float *psd, float *freq, float *y, float *t, const int n);
// Double precision
void dhammwin(double *out, const int N);
void dfft1D(dcomplex_t *out, double *y, const int n);
void dfft1D_many(dcomplex_t *out, double *y, const int n, const int howmany);
void zifft1D_many(dcomplex_t *out, dcomplex_t *y, const int n, const int howmany);
void dfft(double *psd, double *y, const double dt, const int n);
void dnfft(double *psd, double *freq, double *y, double *t, const int n);
// Hints for cython
#ifdef USE_FFTW3
#define _USE_FFTW3 1
#else
#define _USE_FFTW3 0
#endif
