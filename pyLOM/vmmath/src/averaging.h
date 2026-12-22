/*
	Averaging routines
*/
#include <complex.h>
// Floats
void stemporal_mean(float *out, float *X, const int m, const int n);
void ssubtract_mean(float *out, float *X, float *X_mean, const int m, const int n);
void stemporal_variance(float *out, float *X, float *X_mean, const int m, const int n);
void snorm_variance(float *out, float *Xnomean, float *X_var, const int m, const int n);
// Double
void dtemporal_mean(double *out, double *X, const int m, const int n);
void dsubtract_mean(double *out, double *X, double *X_mean, const int m, const int n);
void dtemporal_variance(double *out, double *X, double *X_mean, const int m, const int n);
void dnorm_variance(double *out, double *Xnomean, double *X_var, const int m, const int n);
// Float complex
void ctemporal_mean(float _Complex *out, float _Complex *X, const int m, const int n);
void csubtract_mean(float _Complex *out, float _Complex *X, float _Complex *X_mean, const int m, const int n);
void ctemporal_variance(float *out, float _Complex *X, float _Complex *X_mean, const int m, const int n);
void cnorm_variance(float _Complex *out, float _Complex *Xnomean, float *X_var, const int m, const int n);
// Double complex
void ztemporal_mean(double _Complex *out, double _Complex *X, const int m, const int n);
void zsubtract_mean(double _Complex *out, double _Complex *X, double _Complex *X_mean, const int m, const int n);
void ztemporal_variance(double *out, double _Complex *X, double _Complex *X_mean, const int m, const int n);
void znorm_variance(double _Complex *out, double _Complex *Xnomean, double *X_var, const int m, const int n);
