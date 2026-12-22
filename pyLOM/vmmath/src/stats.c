/*
	Statistics operations
*/
#include <stdlib.h>
#include <math.h>
#include "mpi.h"

#include "stats.h"

#define AC_MAT(A,n,i,j) *((A)+(n)*(i)+(j))
#define POW2(x)         ((x)*(x))
#define CABS2F(z)       (POW2(crealf(z))+POW2(cimagf(z)))
#define CABS2(z)        (POW2(creal(z))+POW2(cimag(z)))


float sRMSE_relative(float *A, float *B, const int m, const int n) {
	/*
		Compute the Root Mean Square Error (RMSE) between two
		matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	float sum1 = 0., norm1 = 0., sum1g = 0.;
	float sum2 = 0., norm2 = 0., sum2g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj,norm1,norm2) shared(A,B) firstprivate(m,n) reduction(+:sum1,sum2)
	#endif
	for(ii = 0; ii < m; ++ii) {
		norm1 = 0.;
		norm2 = 0.;
		for(jj = 0; jj < n; ++jj){
			norm1 += POW2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
			norm2 += POW2(AC_MAT(A,n,ii,jj));
		}
		sum1 += norm1;
		sum2 += norm2;
	}
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&sum2,&sum2g,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	// Return
	return sqrt(sum1g/sum2g);
}

double dRMSE_relative(double *A, double *B, const int m, const int n) {
	/*
		Compute the Root Mean Square Error (RMSE) between two
		matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	double sum1 = 0., norm1 = 0., sum1g = 0.;
	double sum2 = 0., norm2 = 0., sum2g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj,norm1,norm2) shared(A,B) firstprivate(m,n) reduction(+:sum1,sum2)
	#endif
	for(ii = 0; ii < m; ++ii) {
		norm1 = 0.;
		norm2 = 0.;
		for(jj = 0; jj < n; ++jj){
			norm1 += POW2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
			norm2 += POW2(AC_MAT(A,n,ii,jj));
		}
		sum1 += norm1;
		sum2 += norm2;
	}
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&sum2,&sum2g,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	// Return
	return sqrt(sum1g/sum2g);
}

float sRMSE(float *A, float *B, const int m, const int n) {
	/*
		Compute the Root Mean Square Error (RMSE) between two
		matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	float sum1 = 0., norm1 = 0., sum1g = 0.;
	float sum2g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj,norm1) shared(A,B) firstprivate(m,n) reduction(+:sum1)
	#endif
	for(ii = 0; ii < m; ++ii) {
		norm1 = 0.;
		for(jj = 0; jj < n; ++jj){
			norm1 += POW2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
		}
		sum1 += norm1;
	}
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	sum2g = (float)cntg;
	// Return
	return sqrt(sum1g/sum2g);
}

double dRMSE(double *A, double *B, const int m, const int n) {
	/*
		Compute the Root Mean Square Error (RMSE) between two
		matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	double sum1 = 0., norm1 = 0., sum1g = 0.;
	double sum2g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj,norm1) shared(A,B) firstprivate(m,n) reduction(+:sum1)
	#endif
	for(ii = 0; ii < m; ++ii) {
		norm1 = 0.;
		for(jj = 0; jj < n; ++jj){
			norm1 += POW2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
		}
		sum1 += norm1;
	}
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	sum2g = (double)cntg;
	// Return
	return sqrt(sum1g/sum2g);
}

float sMAE(float *A, float *B, const int m, const int n) {
	/*
		Compute the Mean Absolute Error (MAE) between two
		matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	float sum1 = 0., sum1g = 0., sum2g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:sum1)
	#endif
	for(ii = 0; ii < m; ++ii) 
		for(jj = 0; jj < n; ++jj)
			sum1 += fabs(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	sum2g = (float)cntg;
	// Return
	return sum1g/sum2g;
}

double dMAE(double *A, double *B, const int m, const int n) {
	/*
		Compute the Mean Absolute Error (MAE) between two
		matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	double sum1 = 0., sum1g = 0., sum2g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:sum1)
	#endif
	for(ii = 0; ii < m; ++ii) 
		for(jj = 0; jj < n; ++jj)
			sum1 += fabs(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	sum2g = (double)cntg;
	// Return
	return sum1g/sum2g;
}

float sr2(float *A, float *B, const int m, const int n) {
	/*
		Compute the R2 correlation coefficient between two
		matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	float num = 0., den = 0., sum = 0., numg = 0., deng = 0., sumg = 0.;
	// Compute the numerator
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:num,sum)
	#endif
	for(ii = 0; ii < m; ++ii) {
		for(jj = 0; jj < n; ++jj) {
			num += POW2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
			sum += AC_MAT(A,n,ii,jj);
		}
	}
	// Reduce MPI parallel run
	MPI_Allreduce(&num,&numg,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&sum,&sumg,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	sumg /= (float)cntg; // Sum now contains the average
	// Compute the denominator
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:den)
	#endif
	for(ii = 0; ii < m; ++ii)
		for(jj = 0; jj < n; ++jj)
			den += POW2(AC_MAT(A,n,ii,jj) - sumg);
	MPI_Allreduce(&den,&deng,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	// Return
	return 1. - numg/deng;
}

double dr2(double *A, double *B, const int m, const int n) {
	/*
		Compute the R2 correlation coefficient between two
		matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	double num = 0., den = 0., sum = 0., numg = 0., deng = 0., sumg = 0.;
	// Compute the numerator
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:num,sum)
	#endif
	for(ii = 0; ii < m; ++ii) {
		for(jj = 0; jj < n; ++jj) {
			num += POW2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
			sum += AC_MAT(A,n,ii,jj);
		}
	}
	// Reduce MPI parallel run
	MPI_Allreduce(&num,&numg,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&sum,&sumg,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	sumg /= (double)cntg; // Sum now contains the average
	// Compute the denominator
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:den)
	#endif
	for(ii = 0; ii < m; ++ii)
		for(jj = 0; jj < n; ++jj)
			den += POW2(AC_MAT(A,n,ii,jj) - sumg);
	MPI_Allreduce(&den,&deng,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	// Return
	return 1. - numg/deng;
}

void sMRE_array(float *MRE, float *A, float *B, const int m, const int n, const int axis) {
	/*
		Compute the relative error of an array along a certain axis,
		sqrt(sum(|A-B|^2)/sum(|A|^2)), with A the reference.

		A(m,n), B(m,n) -> MRE(m or n depending on axis)
	*/
	int ii, jj, ldim = (axis==0) ? n : m;
	// Auxiliary array
	float *aux;
	aux = (float*)malloc(ldim*sizeof(float));
	// Compute the numerator and denominator
	switch (axis)
	{
	case 0:
		#ifdef USE_OMP
		#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n)
		#endif
		for(jj = 0; jj < n; ++jj) {
			// Set to zero
			MRE[jj] = 0.;
			aux[jj] = 0.;
			for(ii = 0; ii < m; ++ii) {
				// Store the numerator in MRE and the denominator (reference A) in aux
				MRE[jj] += POW2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
				aux[jj] += POW2(AC_MAT(A,n,ii,jj));
			}
		}
		break;
	case 1:
		#ifdef USE_OMP
		#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n)
		#endif
		for(ii = 0; ii < m; ++ii) {
			// Set to zero
			MRE[ii] = 0.;
			aux[ii] = 0.;
			for(jj = 0; jj < n; ++jj) {
				// Store the numerator in MRE and the denominator (reference A) in aux
				MRE[ii] += POW2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
				aux[ii] += POW2(AC_MAT(A,n,ii,jj));
			}
		}
		break;
	default:
		break;
	}
	// Along axis 0 the sums run over the rows, distributed over the ranks
	if (axis == 0) {
		MPI_Allreduce(MPI_IN_PLACE,MRE,ldim,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE,aux,ldim,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	}
	// Compute the metric
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n)
	#endif
	for(ii = 0; ii < ldim; ++ii)
		MRE[ii] = sqrtf(MRE[ii]/aux[ii]);
	// Free aux
	free(aux);
}

void dMRE_array(double *MRE, double *A, double *B, const int m, const int n, const int axis) {
	/*
		Compute the relative error of an array along a certain axis,
		sqrt(sum(|A-B|^2)/sum(|A|^2)), with A the reference.

		A(m,n), B(m,n) -> MRE(m or n depending on axis)
	*/
	int ii, jj, ldim = (axis==0) ? n : m;
	// Auxiliary array
	double *aux;
	aux = (double*)malloc(ldim*sizeof(double));
	// Compute the numerator and denominator
	switch (axis)
	{
	case 0:
		#ifdef USE_OMP
		#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n)
		#endif
		for(jj = 0; jj < n; ++jj) {
			// Set to zero
			MRE[jj] = 0.;
			aux[jj] = 0.;
			for(ii = 0; ii < m; ++ii) {
				// Store the numerator in MRE and the denominator (reference A) in aux
				MRE[jj] += POW2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
				aux[jj] += POW2(AC_MAT(A,n,ii,jj));
			}
		}
		break;
	case 1:
		#ifdef USE_OMP
		#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n)
		#endif
		for(ii = 0; ii < m; ++ii) {
			// Set to zero
			MRE[ii] = 0.;
			aux[ii] = 0.;
			for(jj = 0; jj < n; ++jj) {
				// Store the numerator in MRE and the denominator (reference A) in aux
				MRE[ii] += POW2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
				aux[ii] += POW2(AC_MAT(A,n,ii,jj));
			}
		}
		break;
	default:
		break;
	}
	// Along axis 0 the sums run over the rows, distributed over the ranks
	if (axis == 0) {
		MPI_Allreduce(MPI_IN_PLACE,MRE,ldim,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE,aux,ldim,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	}
	// Compute the metric
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n)
	#endif
	for(ii = 0; ii < ldim; ++ii)
		MRE[ii] = sqrt(MRE[ii]/aux[ii]);
	// Free aux
	free(aux);
}

float cRMSE_relative(float _Complex *A, float _Complex *B, const int m, const int n) {
	/*
		Compute the relative Root Mean Square Error (RMSE) between two
		complex matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	float sum1 = 0., sum1g = 0., sum2 = 0., sum2g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:sum1,sum2)
	#endif
	for(ii = 0; ii < m; ++ii) {
		for(jj = 0; jj < n; ++jj){
			sum1 += CABS2F(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
			sum2 += CABS2F(AC_MAT(A,n,ii,jj));
		}
	}
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&sum2,&sum2g,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	// Return
	return sqrtf(sum1g/sum2g);
}

float cRMSE(float _Complex *A, float _Complex *B, const int m, const int n) {
	/*
		Compute the Root Mean Square Error (RMSE) between two
		complex matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	float sum1 = 0., sum1g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:sum1)
	#endif
	for(ii = 0; ii < m; ++ii)
		for(jj = 0; jj < n; ++jj)
			sum1 += CABS2F(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	// Return
	return sqrtf(sum1g/(float)cntg);
}

float cMAE(float _Complex *A, float _Complex *B, const int m, const int n) {
	/*
		Compute the Mean Absolute Error (MAE) between two
		complex matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	float sum1 = 0., sum1g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:sum1)
	#endif
	for(ii = 0; ii < m; ++ii)
		for(jj = 0; jj < n; ++jj)
			sum1 += cabsf(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	// Return
	return sum1g/(float)cntg;
}

float cr2(float _Complex *A, float _Complex *B, const int m, const int n) {
	/*
		Compute the R2 correlation coefficient between two
		complex matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	float num = 0., den = 0., numg = 0., deng = 0.;
	float sum[2] = {0.,0.}, sumg[2] = {0.,0.}, sre = 0., sim = 0.;
	float _Complex avg;
	// Compute the numerator and the sum of A (real and imaginary parts)
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:num,sre,sim)
	#endif
	for(ii = 0; ii < m; ++ii) {
		for(jj = 0; jj < n; ++jj) {
			num += CABS2F(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
			sre += crealf(AC_MAT(A,n,ii,jj));
			sim += cimagf(AC_MAT(A,n,ii,jj));
		}
	}
	sum[0] = sre; sum[1] = sim;
	// Reduce MPI parallel run
	MPI_Allreduce(&num,&numg,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(sum,sumg,2,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	avg = (sumg[0] + I*sumg[1])/(float)cntg; // average of A
	// Compute the denominator
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A) firstprivate(m,n,avg) reduction(+:den)
	#endif
	for(ii = 0; ii < m; ++ii)
		for(jj = 0; jj < n; ++jj)
			den += CABS2F(AC_MAT(A,n,ii,jj) - avg);
	MPI_Allreduce(&den,&deng,1,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	// Return
	return 1. - numg/deng;
}

void cMRE_array(float *MRE, float _Complex *A, float _Complex *B, const int m, const int n, const int axis) {
	/*
		Compute the relative error of a complex array along a certain axis,
		sqrt(sum(|A-B|^2)/sum(|A|^2)), with A the reference.

		A(m,n), B(m,n) -> MRE(m or n depending on axis)
	*/
	int ii, jj, ldim = (axis==0) ? n : m;
	// Auxiliary array
	float *aux;
	aux = (float*)malloc(ldim*sizeof(float));
	// Compute the numerator and denominator
	switch (axis)
	{
	case 0:
		#ifdef USE_OMP
		#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n)
		#endif
		for(jj = 0; jj < n; ++jj) {
			// Set to zero
			MRE[jj] = 0.;
			aux[jj] = 0.;
			for(ii = 0; ii < m; ++ii) {
				// Store the numerator in MRE and the denominator (reference A) in aux
				MRE[jj] += CABS2F(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
				aux[jj] += CABS2F(AC_MAT(A,n,ii,jj));
			}
		}
		// The sums run over the rows, distributed over the ranks
		MPI_Allreduce(MPI_IN_PLACE,MRE,ldim,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE,aux,ldim,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
		break;
	case 1:
		#ifdef USE_OMP
		#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n)
		#endif
		for(ii = 0; ii < m; ++ii) {
			// Set to zero
			MRE[ii] = 0.;
			aux[ii] = 0.;
			for(jj = 0; jj < n; ++jj) {
				// Store the numerator in MRE and the denominator (reference A) in aux
				MRE[ii] += CABS2F(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
				aux[ii] += CABS2F(AC_MAT(A,n,ii,jj));
			}
		}
		break;
	default:
		break;
	}
	// Compute the metric
	#ifdef USE_OMP
	#pragma omp parallel for private(ii) shared(MRE,aux) firstprivate(ldim)
	#endif
	for(ii = 0; ii < ldim; ++ii)
		MRE[ii] = sqrtf(MRE[ii]/aux[ii]);
	// Free aux
	free(aux);
}

double zRMSE_relative(double _Complex *A, double _Complex *B, const int m, const int n) {
	/*
		Compute the relative Root Mean Square Error (RMSE) between two
		complex matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	double sum1 = 0., sum1g = 0., sum2 = 0., sum2g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:sum1,sum2)
	#endif
	for(ii = 0; ii < m; ++ii) {
		for(jj = 0; jj < n; ++jj){
			sum1 += CABS2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
			sum2 += CABS2(AC_MAT(A,n,ii,jj));
		}
	}
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&sum2,&sum2g,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	// Return
	return sqrt(sum1g/sum2g);
}

double zRMSE(double _Complex *A, double _Complex *B, const int m, const int n) {
	/*
		Compute the Root Mean Square Error (RMSE) between two
		complex matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	double sum1 = 0., sum1g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:sum1)
	#endif
	for(ii = 0; ii < m; ++ii)
		for(jj = 0; jj < n; ++jj)
			sum1 += CABS2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	// Return
	return sqrt(sum1g/(double)cntg);
}

double zMAE(double _Complex *A, double _Complex *B, const int m, const int n) {
	/*
		Compute the Mean Absolute Error (MAE) between two
		complex matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	double sum1 = 0., sum1g = 0.;
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:sum1)
	#endif
	for(ii = 0; ii < m; ++ii)
		for(jj = 0; jj < n; ++jj)
			sum1 += cabs(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
	// Reduce MPI parallel run
	MPI_Allreduce(&sum1,&sum1g,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	// Return
	return sum1g/(double)cntg;
}

double zr2(double _Complex *A, double _Complex *B, const int m, const int n) {
	/*
		Compute the R2 correlation coefficient between two
		complex matrices and return it

		A(m,n), B(m,n)
	*/
	int ii, jj;
	long cnt = (long)m*(long)n, cntg = 0;
	double num = 0., den = 0., numg = 0., deng = 0.;
	double sum[2] = {0.,0.}, sumg[2] = {0.,0.}, sre = 0., sim = 0.;
	double _Complex avg;
	// Compute the numerator and the sum of A (real and imaginary parts)
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n) reduction(+:num,sre,sim)
	#endif
	for(ii = 0; ii < m; ++ii) {
		for(jj = 0; jj < n; ++jj) {
			num += CABS2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
			sre += creal(AC_MAT(A,n,ii,jj));
			sim += cimag(AC_MAT(A,n,ii,jj));
		}
	}
	sum[0] = sre; sum[1] = sim;
	// Reduce MPI parallel run
	MPI_Allreduce(&num,&numg,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(sum,sumg,2,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	MPI_Allreduce(&cnt,&cntg,1,MPI_LONG,MPI_SUM,MPI_COMM_WORLD); // number of entries over all ranks
	avg = (sumg[0] + I*sumg[1])/(double)cntg; // average of A
	// Compute the denominator
	#ifdef USE_OMP
	#pragma omp parallel for private(ii,jj) shared(A) firstprivate(m,n,avg) reduction(+:den)
	#endif
	for(ii = 0; ii < m; ++ii)
		for(jj = 0; jj < n; ++jj)
			den += CABS2(AC_MAT(A,n,ii,jj) - avg);
	MPI_Allreduce(&den,&deng,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	// Return
	return 1. - numg/deng;
}

void zMRE_array(double *MRE, double _Complex *A, double _Complex *B, const int m, const int n, const int axis) {
	/*
		Compute the relative error of a complex array along a certain axis,
		sqrt(sum(|A-B|^2)/sum(|A|^2)), with A the reference.

		A(m,n), B(m,n) -> MRE(m or n depending on axis)
	*/
	int ii, jj, ldim = (axis==0) ? n : m;
	// Auxiliary array
	double *aux;
	aux = (double*)malloc(ldim*sizeof(double));
	// Compute the numerator and denominator
	switch (axis)
	{
	case 0:
		#ifdef USE_OMP
		#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n)
		#endif
		for(jj = 0; jj < n; ++jj) {
			// Set to zero
			MRE[jj] = 0.;
			aux[jj] = 0.;
			for(ii = 0; ii < m; ++ii) {
				// Store the numerator in MRE and the denominator (reference A) in aux
				MRE[jj] += CABS2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
				aux[jj] += CABS2(AC_MAT(A,n,ii,jj));
			}
		}
		// The sums run over the rows, distributed over the ranks
		MPI_Allreduce(MPI_IN_PLACE,MRE,ldim,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE,aux,ldim,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
		break;
	case 1:
		#ifdef USE_OMP
		#pragma omp parallel for private(ii,jj) shared(A,B) firstprivate(m,n)
		#endif
		for(ii = 0; ii < m; ++ii) {
			// Set to zero
			MRE[ii] = 0.;
			aux[ii] = 0.;
			for(jj = 0; jj < n; ++jj) {
				// Store the numerator in MRE and the denominator (reference A) in aux
				MRE[ii] += CABS2(AC_MAT(A,n,ii,jj) - AC_MAT(B,n,ii,jj));
				aux[ii] += CABS2(AC_MAT(A,n,ii,jj));
			}
		}
		break;
	default:
		break;
	}
	// Compute the metric
	#ifdef USE_OMP
	#pragma omp parallel for private(ii) shared(MRE,aux) firstprivate(ldim)
	#endif
	for(ii = 0; ii < ldim; ++ii)
		MRE[ii] = sqrt(MRE[ii]/aux[ii]);
	// Free aux
	free(aux);
}
