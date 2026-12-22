/*
	Regression operations
*/
#include <complex.h>
// Float version
int sleast_squares(float *out, float *A, float *b, const int m, const int n);
int sridge_regression(float *out, float *A, float *b, float lam, const int m, const int n);
// Double version
int dleast_squares(double *out, double *A, double *b, const int m, const int n);
int dridge_regression(double *out, double *A, double *b, double lam, const int m, const int n);
// Float complex version
int cleast_squares(float _Complex *out, float _Complex *A, float _Complex *b, const int m, const int n);
int cridge_regression(float _Complex *out, float _Complex *A, float _Complex *b, float lam, const int m, const int n);
// Double complex version
int zleast_squares(double _Complex *out, double _Complex *A, double _Complex *b, const int m, const int n);
int zridge_regression(double _Complex *out, double _Complex *A, double _Complex *b, double lam, const int m, const int n);
