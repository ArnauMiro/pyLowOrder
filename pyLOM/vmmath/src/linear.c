/*
	Linear operator
*/
#include <math.h>
#include <stdbool.h>
#include <complex.h>
#include <string.h>
#include <stdlib.h>
#include "mpi.h"
typedef float  _Complex scomplex_t;
typedef double _Complex dcomplex_t;

#ifdef USE_MKL
#define MKL_Complex8  scomplex_t
#define MKL_Complex16 dcomplex_t
#include "mkl.h"
#include "mkl_lapacke.h"
#else
#include "cblas.h"
#include "lapacke.h"
#endif

#include "averaging.h"
#include "vector_matrix.h"
#include "truncation.h"
#include "linear.h"

#define AC_MAT(A,n,i,j) *((A)+(n)*(i)+(j))

void sconcatenate(float *Y, float *Z, float **X, int *n_list, const int n_matrix, const int m, const int n_total, int remove_mean) {

    int ii, jj, n_jj; 

    float *X_mean;
    float *X_meanless;
    int n_sum = 0;
    X_mean = (float*)malloc(m*sizeof(float));

    for (jj=0; jj<n_matrix; ++jj){
        n_jj = n_list[jj];

        if (remove_mean){
            X_meanless = (float*)malloc(m*n_jj*sizeof(float));
            stemporal_mean(X_mean, X[jj], m, n_jj);
            ssubtract_mean(X_meanless, X[jj], X_mean, m, n_jj);

            for (ii=0; ii<m; ++ii){
                memcpy(&Y[ii*n_total+n_sum], &X_meanless[ii*n_jj], (n_jj-1)*sizeof(float));
                memcpy(&Z[ii*n_total+n_sum], &X_meanless[ii*n_jj+1], (n_jj-1)*sizeof(float));
            }
            free(X_meanless);
        }
        else {
            for (ii=0; ii<m; ++ii){
                memcpy(&Y[ii*n_total+n_sum], &X[jj][ii*n_jj], (n_jj-1)*sizeof(float));
                memcpy(&Z[ii*n_total+n_sum], &X[jj][ii*n_jj+1], (n_jj-1)*sizeof(float));
            }
        }
        n_sum += n_jj-1;
    }
    free(X_mean);
}

void dconcatenate(double *Y, double *Z, double **X, int *n_list, const int n_matrix, const int m, const int n_total, int remove_mean) {

    int ii, jj, n_jj; 

    double *X_mean;
    double *X_meanless;
    int n_sum = 0;
    X_mean = (double*)malloc(m*sizeof(double));

    for (jj=0; jj<n_matrix; ++jj){
        n_jj = n_list[jj];

        if (remove_mean){
            X_meanless = (double*)malloc(m*n_jj*sizeof(double));
            dtemporal_mean(X_mean, X[jj], m, n_jj);
            dsubtract_mean(X_meanless, X[jj], X_mean, m, n_jj);

            for (ii=0; ii<m; ++ii){
                memcpy(&Y[ii*n_total+n_sum], &X_meanless[ii*n_jj], (n_jj-1)*sizeof(double));
                memcpy(&Z[ii*n_total+n_sum], &X_meanless[ii*n_jj+1], (n_jj-1)*sizeof(double));
            }
            free(X_meanless);
        }
        else {
            for (ii=0; ii<m; ++ii){
                memcpy(&Y[ii*n_total+n_sum], &X[jj][ii*n_jj], (n_jj-1)*sizeof(double));
                memcpy(&Z[ii*n_total+n_sum], &X[jj][ii*n_jj+1], (n_jj-1)*sizeof(double));
        
            }
        }
        n_sum += n_jj-1;
    }
    free(X_mean);
}

void sseparate(float *Y, float *Z, float *X, const int m, const int n, int remove_mean) {

    int ii;

    float *X_mean;
    float *X_meanless;
    X_mean       = (float*)malloc(m*sizeof(float));

    if (remove_mean){
        X_meanless = (float*)malloc(m*n*sizeof(float));
        stemporal_mean(X_mean, X, m, n);
        ssubtract_mean(X_meanless, X, X_mean, m, n);
        
        for (ii=0; ii<m; ++ii){
            memcpy(&Y[ii*(n-1)], &X_meanless[ii*n], (n-1)*sizeof(float));
            memcpy(&Z[ii*(n-1)], &X_meanless[ii*n+1], (n-1)*sizeof(float));
        }
        free(X_meanless);
    }
    else {
        for (ii=0; ii<m; ++ii){
            memcpy(&Y[ii*(n-1)], &X[ii*n], (n-1)*sizeof(float));
            memcpy(&Z[ii*(n-1)], &X[ii*n+1], (n-1)*sizeof(float));
        }
    }
    free(X_mean);
}

void dseparate(double *Y, double *Z, double *X, const int m, const int n, int remove_mean) {

    int ii;

    double *X_mean;
    double *X_meanless;
    X_mean       = (double*)malloc(m*sizeof(double));

    if (remove_mean){
        X_meanless = (double*)malloc(m*n*sizeof(double));
        dtemporal_mean(X_mean, X, m, n);
        dsubtract_mean(X_meanless, X, X_mean, m, n);
        
        for (ii=0; ii<m; ++ii){
            memcpy(&Y[ii*(n-1)], &X_meanless[ii*n], (n-1)*sizeof(double));
            memcpy(&Z[ii*(n-1)], &X_meanless[ii*n+1], (n-1)*sizeof(double));
        }
        free(X_meanless);
    }
    else {
        for (ii=0; ii<m; ++ii){
            memcpy(&Y[ii*(n-1)], &X[ii*n], (n-1)*sizeof(double));
            memcpy(&Z[ii*(n-1)], &X[ii*n+1], (n-1)*sizeof(double));
        }
    }
    free(X_mean);
}
