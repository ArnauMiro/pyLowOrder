/*
	Statistics operations
*/
#include <complex.h>
// Float version
float sRMSE(float *A, float *B, const int m, const int n);
float sRMSE_relative(float *A, float *B, const int m, const int n);
float sMAE(float *A, float *B, const int m, const int n);
float sr2(float *A, float *B, const int m, const int n);
void  sMRE_array(float *MRE, float *A, float *B, const int m, const int n, const int axis);
// Double version
double dRMSE(double *A, double *B, const int m, const int n);
double dRMSE_relative(double *A, double *B, const int m, const int n);
double dMAE(double *A, double *B, const int m, const int n);
double dr2(double *A, double *B, const int m, const int n);
void   dMRE_array(double *MRE, double *A, double *B, const int m, const int n, const int axis);
// Float complex version
float cRMSE(float _Complex *A, float _Complex *B, const int m, const int n);
float cRMSE_relative(float _Complex *A, float _Complex *B, const int m, const int n);
float cMAE(float _Complex *A, float _Complex *B, const int m, const int n);
float cr2(float _Complex *A, float _Complex *B, const int m, const int n);
void cMRE_array(float *MRE, float _Complex *A, float _Complex *B, const int m, const int n, const int axis);
// Double complex version
double zRMSE(double _Complex *A, double _Complex *B, const int m, const int n);
double zRMSE_relative(double _Complex *A, double _Complex *B, const int m, const int n);
double zMAE(double _Complex *A, double _Complex *B, const int m, const int n);
double zr2(double _Complex *A, double _Complex *B, const int m, const int n);
void zMRE_array(double *MRE, double _Complex *A, double _Complex *B, const int m, const int n, const int axis);
