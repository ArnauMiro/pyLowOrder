/*
	QR - QR decomposition of a matrix
*/
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <stdio.h>
#include "mpi.h"
typedef float  _Complex scomplex_t;
typedef double _Complex dcomplex_t;

#ifdef USE_MKL
#define MKL_Complex8  scomplex_t
#define MKL_Complex16 dcomplex_t
#include "mkl.h"
#include "mkl_lapacke.h"
#else
// Due to a bug on OpenBLAS we need to switch the
// SVD computation routine
#define USE_LAPACK_GESVD
#include "cblas.h"
#include "lapacke.h"
#endif

#include "vector_matrix.h"
#include "qr.h"

#define AC_MAT(A,n,i,j) *((A)+(n)*(i)+(j))
#define MIN(a,b)         ((a)<(b)) ? (a) : (b)
#define MAX(a,b)         ((a)>(b)) ? (a) : (b)
#define POW2(x)          ((x)*(x))


int sqr(float *Q, float *R, float *A, const int m, const int n) {
	/*
		QR factorization using LAPACK.

		Q(m,n) is the Q matrix and must come preallocated
		R(n,n) is the R matrix and must come preallocated
	*/
	int info = 0, ii, jj;
	float *tau;
	// An empty matrix (no rows, e.g. the empty partition of a rank): no Q and a zero R
	if (m == 0) {memset(R,0,n*n*sizeof(float)); return info;}
	// Allocate
	tau = (float*)malloc(n*n*sizeof(float));
	// Copy A to Q
	memcpy(Q,A,m*n*sizeof(float));
	// Run LAPACK dgerqf - QR factorization on A
	info = LAPACKE_sgeqrf(
		LAPACK_ROW_MAJOR, // int  		matrix_layout
					   m, // int  		m
					   n, // int  		n
					   Q, // float*  	a
					   n, // int  		lda
					 tau  // float * 	tau
	);
	if (!(info==0)) {free(tau); return info;}
	// Copy Ri matrix
	memset(R,0,n*n*sizeof(float));
	for(ii=0;ii<n;++ii)
		for(jj=ii;jj<n;++jj)
			AC_MAT(R,n,ii,jj) = AC_MAT(Q,n,ii,jj);
	// Run LAPACK dorgqr - Generate Q matrix
	info = LAPACKE_sorgqr(
		LAPACK_ROW_MAJOR, // int  		matrix_layout
					   m, // int  		m
					   n, // int  		n
					   n, // int  		k
					   Q, // float*  	a
					   n, // int  		lda
					 tau  // float * 	tau
	);
	if (!(info==0)) {free(tau); return info;}
	free(tau);
	// Find the semi-positive unique solution
	for(ii=0;ii<n;++ii)
		if(AC_MAT(R,n,ii,ii) < 0){
			for(jj=ii;jj<n;++jj)
				AC_MAT(R,n,ii,jj) = -AC_MAT(R,n,ii,jj);
			for(jj=0;jj<m;++jj)
				AC_MAT(Q,n,jj,ii) = -AC_MAT(Q,n,jj,ii);
		}
	return info;
}

int dqr(double *Q, double *R, double *A, const int m, const int n) {
	/*
		QR factorization using LAPACK.

		Q(m,n) is the Q matrix and must come preallocated
		R(n,n) is the R matrix and must come preallocated
	*/
	int info = 0, ii, jj;
	double *tau;
	// An empty matrix (no rows, e.g. the empty partition of a rank): no Q and a zero R
	if (m == 0) {memset(R,0,n*n*sizeof(double)); return info;}
	// Allocate
	tau = (double*)malloc(n*n*sizeof(double));
	// Copy A to Q
	memcpy(Q,A,m*n*sizeof(double));
	// Run LAPACK dgerqf - QR factorization on A
	info = LAPACKE_dgeqrf(
		LAPACK_ROW_MAJOR, // int  		matrix_layout
					   m, // int  		m
					   n, // int  		n
					   Q, // double*  	a
					   n, // int  		lda
					 tau  // double * 	tau
	);
	if (!(info==0)) {free(tau); return info;}
	// Copy Ri matrix
	memset(R,0,n*n*sizeof(double));
	for(ii=0;ii<n;++ii)
		for(jj=ii;jj<n;++jj)
			AC_MAT(R,n,ii,jj) = AC_MAT(Q,n,ii,jj);
	// Run LAPACK dorgqr - Generate Q matrix
	info = LAPACKE_dorgqr(
		LAPACK_ROW_MAJOR, // int  		matrix_layout
					   m, // int  		m
					   n, // int  		n
					   n, // int  		k
					   Q, // double*  	a
					   n, // int  		lda
					 tau  // double * 	tau
	);
	if (!(info==0)) {free(tau); return info;}
	free(tau);
	// Find the semi-positive unique solution
	for(ii=0;ii<n;++ii)
		if(AC_MAT(R,n,ii,ii) < 0){
			for(jj=ii;jj<n;++jj)
				AC_MAT(R,n,ii,jj) = -AC_MAT(R,n,ii,jj);
			for(jj=0;jj<m;++jj)
				AC_MAT(Q,n,jj,ii) = -AC_MAT(Q,n,jj,ii);
		}
	return info;
}

int cqr(scomplex_t *Q, scomplex_t *R, scomplex_t *A, const int m, const int n) {
	/*
		QR factorization using LAPACK.

		Q(m,n) is the Q matrix and must come preallocated
		R(n,n) is the R matrix and must come preallocated
	*/
	int info = 0, ii, jj;
	scomplex_t *tau;
	// An empty matrix (no rows, e.g. the empty partition of a rank): no Q and a zero R
	if (m == 0) {memset(R,0,n*n*sizeof(scomplex_t)); return info;}
	// Allocate
	tau = (scomplex_t*)malloc(n*n*sizeof(scomplex_t));
	// Copy A to Q
	memcpy(Q,A,m*n*sizeof(scomplex_t));
	// Run LAPACK dgerqf - QR factorization on A
	info = LAPACKE_cgeqrf(
		LAPACK_ROW_MAJOR, // int  		matrix_layout
					   m, // int  		m
					   n, // int  		n
					   Q, // scomplex_t* a
					   n, // int  		lda
					 tau  // scomplex_t* tau
	);
	if (!(info==0)) {free(tau); return info;}
	// Copy Ri matrix
	memset(R,0,n*n*sizeof(scomplex_t));
	for(ii=0;ii<n;++ii)
		for(jj=ii;jj<n;++jj)
			AC_MAT(R,n,ii,jj) = AC_MAT(Q,n,ii,jj);
	// Run LAPACK dorgqr - Generate Q matrix
	info = LAPACKE_cungqr(
		LAPACK_ROW_MAJOR, // int  		matrix_layout
					   m, // int  		m
					   n, // int  		n
					   n, // int  		k
					   Q, // scomplex_t* a
					   n, // int  		lda
					 tau  // scomplex_t* tau
	);
	if (!(info==0)) {free(tau); return info;}
	free(tau);
	// Find the semi-positive unique solution
	for(ii=0;ii<n;++ii)
		if(crealf(AC_MAT(R,n,ii,ii)) < 0){
			for(jj=ii;jj<n;++jj)
				AC_MAT(R,n,ii,jj) = -AC_MAT(R,n,ii,jj);
			for(jj=0;jj<m;++jj)
				AC_MAT(Q,n,jj,ii) = -AC_MAT(Q,n,jj,ii);
		}
	return info;
}

int zqr(dcomplex_t *Q, dcomplex_t *R, dcomplex_t *A, const int m, const int n) {
	/*
		QR factorization using LAPACK.

		Q(m,n) is the Q matrix and must come preallocated
		R(n,n) is the R matrix and must come preallocated
	*/
	int info = 0, ii, jj;
	dcomplex_t *tau;
	// An empty matrix (no rows, e.g. the empty partition of a rank): no Q and a zero R
	if (m == 0) {memset(R,0,n*n*sizeof(dcomplex_t)); return info;}
	// Allocate
	tau = (dcomplex_t*)malloc(n*n*sizeof(dcomplex_t));
	// Copy A to Q
	memcpy(Q,A,m*n*sizeof(dcomplex_t));
	// Run LAPACK dgerqf - QR factorization on A
	info = LAPACKE_zgeqrf(
		LAPACK_ROW_MAJOR, // int  		matrix_layout
					   m, // int  		m
					   n, // int  		n
					   Q, // dcomplex_t* a
					   n, // int  		lda
					 tau  // dcomplex_t* tau
	);
	if (!(info==0)) {free(tau); return info;}
	// Copy Ri matrix
	memset(R,0,n*n*sizeof(dcomplex_t));
	for(ii=0;ii<n;++ii)
		for(jj=ii;jj<n;++jj)
			AC_MAT(R,n,ii,jj) = AC_MAT(Q,n,ii,jj);
	// Run LAPACK dorgqr - Generate Q matrix
	info = LAPACKE_zungqr(
		LAPACK_ROW_MAJOR, // int  		matrix_layout
					   m, // int  		m
					   n, // int  		n
					   n, // int  		k
					   Q, // dcomplex_t* a
					   n, // int  		lda
					 tau  // dcomplex_t* tau
	);
	if (!(info==0)) {free(tau); return info;}
	free(tau);
	// Find the semi-positive unique solution
	for(ii=0;ii<n;++ii)
		if(creal(AC_MAT(R,n,ii,ii)) < 0){
			for(jj=ii;jj<n;++jj)
				AC_MAT(R,n,ii,jj) = -AC_MAT(R,n,ii,jj);
			for(jj=0;jj<m;++jj)
				AC_MAT(Q,n,jj,ii) = -AC_MAT(Q,n,jj,ii);
		}
	return info;
}

int nextPowerOf2(int n) {
	int p = 1;
	if (n && !(n & (n - 1))) return n;
	while (p < n) p <<= 1;
	return p;
}

int stsqr(float *Qi, float *R, float *Ai, const int m, const int n) {
	/*
		Single value decomposition (SVD) using TSQR algorithm from
		J. Demmel, L. Grigori, M. Hoemmen, and J. Langou, ‘Communication-optimal Parallel
		and Sequential QR and LU Factorizations’, SIAM J. Sci. Comput.,
		vol. 34, no. 1, pp. A206–A239, Jan. 2012,

		doi: 10.1137/080731992.

		Ai(m,n)  data matrix dispersed on each processor.

		Qi(m,n)  Q matrix per processor.
		R(n,n)   R matrix.
	*/
	int info = 0, ii, jj, n2 = n*2, ilevel, blevel, mask, empty;
	int mpi_rank, mpi_size;
	float *Q1i, *Q2i, *Q2l, *QW, *C;
	// Recover rank and size
	MPI_Comm_rank(MPI_COMM_WORLD,&mpi_rank);
	MPI_Comm_size(MPI_COMM_WORLD,&mpi_size);
	// Memory allocation
	Q1i = (float*)malloc(m*n*sizeof(float));
	Q2i = (float*)malloc(n2*n*sizeof(float));
	QW  = (float*)malloc(n*n*sizeof(float));
	C   = (float*)malloc(n2*n*sizeof(float));
	// Preallocate QW to identity
	memset(QW,0.,n*n*sizeof(float));
	for (ii=0; ii<n; ++ii)
		AC_MAT(QW,n,ii,ii) = 1.;
	// Algorithm 1 from Demmel et al (2012)
	// 1: QR Factorization on Ai to obtain Q1i and Ri
	info = sqr(Q1i,R,Ai,m,n); if (!(info==0)) return info;
	// Reduction, every processor sends R and computes V2i
	int next_power = nextPowerOf2(mpi_size);
	int nlevels    = (int)(log2(next_power));
	int prank;
	Q2l = (float*)malloc(nlevels*n2*n*sizeof(float));
	for (blevel=1,ilevel=0; blevel < next_power; blevel<<=1,++ilevel) {
		// Store R in the upper part of the C matrix
		for (ii=0; ii<n; ++ii)
			for (jj=0; jj<n; ++jj)
				AC_MAT(C,n,ii,jj) = AC_MAT(R,n,ii,jj);
		// Decide who sends and who receives, use R as buffer
		prank = mpi_rank^blevel;
		if (mpi_rank&blevel) {
			if (prank < mpi_size) MPI_Send(R,n*n,MPI_FLOAT,prank,0,MPI_COMM_WORLD);
		} else {
			// Receive R
			if (prank < mpi_size) {
				// Check whether this rank and the ranks it received from hold no rows (empty partitions, zero R)
				for (ii=0,empty=1; ii<n*n && empty; ++ii) empty = (R[ii] == 0.);
				MPI_Recv(R,n*n,MPI_FLOAT,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
				if (!empty) {
					// Store R in the lower part of the C matrix
					for (ii=0; ii<n; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(C,n,ii+n,jj) = AC_MAT(R,n,ii,jj);
					// 2: QR from the C matrix, reuse C and R
					info = sqr(Q2i,R,C,n2,n); if (!(info==0)) return info;
					// Store Q2i from this level
//					smatmul(Q2i,C,QW,n2,n,n);
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = AC_MAT(Q2i,n,ii,jj);
				} else {
					// Keep the partner's R and pass all of Q to it, Q2i = [0; I]. The QR of [0; R]
					// would lose the orthonormality of Q when A is rank deficient
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = (ii-n == jj) ? 1. : 0.;
				}
			}
		}
	}
	// At this point R is correct on processor 0
	// Broadcast R and its part of the Q matrix
	if (mpi_size > 1) {
		for (blevel = 1 << (nlevels-1),mask=blevel-1,ilevel=nlevels-1; blevel >= 1; blevel>>=1,mask>>=1,--ilevel) {
			if ( ((mpi_rank^0)&mask) == 0 ) {
				// Obtain Q2i for this level - use C as buffer
				for (ii=0; ii<n2; ++ii)
					for (jj=0; jj<n; ++jj)
						AC_MAT(C,n,ii,jj) = AC_MAT(Q2l,n,ii+ilevel*n2,jj);
				// Multiply by QW either set to identity or allocated to a value
				// Store into Q2i
				smatmul(Q2i,C,QW,n2,n,n);
				// Communications scheme
				prank = mpi_rank^blevel;
				if ( ((mpi_rank^0)&blevel)) {
					if (prank < mpi_size) { // Receive
						MPI_Recv(C,n2*n,MPI_FLOAT,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
						// Recover R from the upper part of C and QW from the lower part
						for (ii=0; ii<n; ++ii)
							for (jj=0; jj<n; ++jj) {
								AC_MAT(R,n,ii,jj)  = AC_MAT(C,n,ii,jj);
								AC_MAT(QW,n,ii,jj) = AC_MAT(C,n,ii+n,jj);
							}
					}
				} else {
					if (prank < mpi_size) { // Send C
						// Set up C matrix for sending
						// Store R in the upper part and Q2i on the lower part
						// Store Q2i of this rank to QW
						for(ii=0;ii<n;++ii)
							for(jj=ii;jj<n;++jj) {
								AC_MAT(C,n,ii,jj)   = AC_MAT(R,n,ii,jj);
								AC_MAT(C,n,ii+n,jj) = AC_MAT(Q2i,n,ii+n,jj);
								AC_MAT(QW,n,ii,jj)  = AC_MAT(Q2i,n,ii,jj);
							}
						MPI_Send(C,n2*n,MPI_FLOAT,prank,0,MPI_COMM_WORLD);
					}
				}
			}
		}
	}
	// Free memory
	free(Q2i); free(Q2l); free(C);
	// Multiply Q1i and QW to obtain Qi
	smatmul(Qi,Q1i,QW,m,n,n);
	free(Q1i); free(QW);
	return info;
}

int dtsqr(double *Qi, double *R, double *Ai, const int m, const int n) {
	/*
		Single value decomposition (SVD) using TSQR algorithm from
		J. Demmel, L. Grigori, M. Hoemmen, and J. Langou, ‘Communication-optimal Parallel
		and Sequential QR and LU Factorizations’, SIAM J. Sci. Comput.,
		vol. 34, no. 1, pp. A206–A239, Jan. 2012,

		doi: 10.1137/080731992.

		Ai(m,n)  data matrix dispersed on each processor.

		Qi(m,n)  Q matrix per processor.
		R(n,n)   R matrix.
	*/
	int info = 0, ii, jj, n2 = n*2, ilevel, blevel, mask, empty;
	int mpi_rank, mpi_size;
	double *Q1i, *Q2i, *Q2l, *QW, *C;
	// Recover rank and size
	MPI_Comm_rank(MPI_COMM_WORLD,&mpi_rank);
	MPI_Comm_size(MPI_COMM_WORLD,&mpi_size);
	// Memory allocation
	Q1i = (double*)malloc(m*n*sizeof(double));
	Q2i = (double*)malloc(n2*n*sizeof(double));
	QW  = (double*)malloc(n*n*sizeof(double));
	C   = (double*)malloc(n2*n*sizeof(double));
	// Preallocate QW to identity
	memset(QW,0.,n*n*sizeof(double));
	for (ii=0; ii<n; ++ii)
		AC_MAT(QW,n,ii,ii) = 1.;
	// Algorithm 1 from Demmel et al (2012)
	// 1: QR Factorization on Ai to obtain Q1i and Ri
	info = dqr(Q1i,R,Ai,m,n); if (!(info==0)) return info;
	// Reduction, every processor sends R and computes V2i
	int next_power = nextPowerOf2(mpi_size);
	int nlevels    = (int)(log2(next_power));
	int prank;
	Q2l = (double*)malloc(nlevels*n2*n*sizeof(double));
	for (blevel=1,ilevel=0; blevel < next_power; blevel<<=1,++ilevel) {
		// Store R in the upper part of the C matrix
		for (ii=0; ii<n; ++ii)
			for (jj=0; jj<n; ++jj)
				AC_MAT(C,n,ii,jj) = AC_MAT(R,n,ii,jj);
		// Decide who sends and who receives, use R as buffer
		prank = mpi_rank^blevel;
		if (mpi_rank&blevel) {
			if (prank < mpi_size) MPI_Send(R,n*n,MPI_DOUBLE,prank,0,MPI_COMM_WORLD);
		} else {
			// Receive R
			if (prank < mpi_size) {
				// Check whether this rank and the ranks it received from hold no rows (empty partitions, zero R)
				for (ii=0,empty=1; ii<n*n && empty; ++ii) empty = (R[ii] == 0.);
				MPI_Recv(R,n*n,MPI_DOUBLE,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
				if (!empty) {
					// Store R in the lower part of the C matrix
					for (ii=0; ii<n; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(C,n,ii+n,jj) = AC_MAT(R,n,ii,jj);
					// 2: QR from the C matrix, reuse C and R
					info = dqr(Q2i,R,C,n2,n); if (!(info==0)) return info;
					// Store Q2i from this level
//					dmatmul(Q2i,C,QW,n2,n,n);
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = AC_MAT(Q2i,n,ii,jj);
				} else {
					// Keep the partner's R and pass all of Q to it, Q2i = [0; I]. The QR of [0; R]
					// would lose the orthonormality of Q when A is rank deficient
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = (ii-n == jj) ? 1. : 0.;
				}
			}
		}
	}
	// At this point R is correct on processor 0
	// Broadcast R and its part of the Q matrix
	if (mpi_size > 1) {
		for (blevel = 1 << (nlevels-1),mask=blevel-1,ilevel=nlevels-1; blevel >= 1; blevel>>=1,mask>>=1,--ilevel) {
			if ( ((mpi_rank^0)&mask) == 0 ) {
				// Obtain Q2i for this level - use C as buffer
				for (ii=0; ii<n2; ++ii)
					for (jj=0; jj<n; ++jj)
						AC_MAT(C,n,ii,jj) = AC_MAT(Q2l,n,ii+ilevel*n2,jj);
				// Multiply by QW either set to identity or allocated to a value
				// Store into Q2i
				dmatmul(Q2i,C,QW,n2,n,n);
				// Communications scheme
				prank = mpi_rank^blevel;
				if ( ((mpi_rank^0)&blevel)) {
					if (prank < mpi_size) { // Receive
						MPI_Recv(C,n2*n,MPI_DOUBLE,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
						// Recover R from the upper part of C and QW from the lower part
						for (ii=0; ii<n; ++ii)
							for (jj=0; jj<n; ++jj) {
								AC_MAT(R,n,ii,jj)  = AC_MAT(C,n,ii,jj);
								AC_MAT(QW,n,ii,jj) = AC_MAT(C,n,ii+n,jj);
							}
					}
				} else {
					if (prank < mpi_size) { // Send C
						// Set up C matrix for sending
						// Store R in the upper part and Q2i on the lower part
						// Store Q2i of this rank to QW
						for(ii=0;ii<n;++ii)
							for(jj=ii;jj<n;++jj) {
								AC_MAT(C,n,ii,jj)   = AC_MAT(R,n,ii,jj);
								AC_MAT(C,n,ii+n,jj) = AC_MAT(Q2i,n,ii+n,jj);
								AC_MAT(QW,n,ii,jj)  = AC_MAT(Q2i,n,ii,jj);
							}
						MPI_Send(C,n2*n,MPI_DOUBLE,prank,0,MPI_COMM_WORLD);
					}
				}
			}
		}
	}
	// Free memory
	free(Q2i); free(Q2l); free(C);
	// Multiply Q1i and QW to obtain Qi
	dmatmul(Qi,Q1i,QW,m,n,n);
	free(Q1i); free(QW);
	return info;
}

int ctsqr(scomplex_t *Qi, scomplex_t *R, scomplex_t *Ai, const int m, const int n) {
	/*
		Single value decomposition (SVD) using TSQR algorithm from
		J. Demmel, L. Grigori, M. Hoemmen, and J. Langou, ‘Communication-optimal Parallel
		and Sequential QR and LU Factorizations’, SIAM J. Sci. Comput.,
		vol. 34, no. 1, pp. A206–A239, Jan. 2012,

		doi: 10.1137/080731992.

		Ai(m,n)  data matrix dispersed on each processor.

		Qi(m,n)  Q matrix per processor.
		R(n,n)   R matrix.
	*/
	int info = 0, ii, jj, n2 = n*2, ilevel, blevel, mask, empty;
	int mpi_rank, mpi_size;
	scomplex_t *Q1i, *Q2i, *Q2l, *QW, *C;
	// Recover rank and size
	MPI_Comm_rank(MPI_COMM_WORLD,&mpi_rank);
	MPI_Comm_size(MPI_COMM_WORLD,&mpi_size);
	// Memory allocation
	Q1i = (scomplex_t*)malloc(m*n*sizeof(scomplex_t));
	Q2i = (scomplex_t*)malloc(n2*n*sizeof(scomplex_t));
	QW  = (scomplex_t*)malloc(n*n*sizeof(scomplex_t));
	C   = (scomplex_t*)malloc(n2*n*sizeof(scomplex_t));
	// Preallocate QW to identity
	memset(QW,0.,n*n*sizeof(scomplex_t));
	for (ii=0; ii<n; ++ii)
		AC_MAT(QW,n,ii,ii) = 1. + 0.*I;
	// Algorithm 1 from Demmel et al (2012)
	// 1: QR Factorization on Ai to obtain Q1i and Ri
	info = cqr(Q1i,R,Ai,m,n); if (!(info==0)) return info;
	// Reduction, every processor sends R and computes V2i
	int next_power = nextPowerOf2(mpi_size);
	int nlevels    = (int)(log2(next_power));
	int prank;
	Q2l = (scomplex_t*)malloc(nlevels*n2*n*sizeof(scomplex_t));
	for (blevel=1,ilevel=0; blevel < next_power; blevel<<=1,++ilevel) {
		// Store R in the upper part of the C matrix
		for (ii=0; ii<n; ++ii)
			for (jj=0; jj<n; ++jj)
				AC_MAT(C,n,ii,jj) = AC_MAT(R,n,ii,jj);
		// Decide who sends and who receives, use R as buffer
		prank = mpi_rank^blevel;
		if (mpi_rank&blevel) {
			if (prank < mpi_size) MPI_Send(R,n*n,MPI_C_FLOAT_COMPLEX,prank,0,MPI_COMM_WORLD);
		} else {
			// Receive R
			if (prank < mpi_size) {
				// Check whether this rank and the ranks it received from hold no rows (empty partitions, zero R)
				for (ii=0,empty=1; ii<n*n && empty; ++ii) empty = (R[ii] == 0.);
				MPI_Recv(R,n*n,MPI_C_FLOAT_COMPLEX,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
				if (!empty) {
					// Store R in the lower part of the C matrix
					for (ii=0; ii<n; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(C,n,ii+n,jj) = AC_MAT(R,n,ii,jj);
					// 2: QR from the C matrix, reuse C and R
					info = cqr(Q2i,R,C,n2,n); if (!(info==0)) return info;
					// Store Q2i from this level
//					cmatmul(Q2i,C,QW,n2,n,n);
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = AC_MAT(Q2i,n,ii,jj);
				} else {
					// Keep the partner's R and pass all of Q to it, Q2i = [0; I]. The QR of [0; R]
					// would lose the orthonormality of Q when A is rank deficient
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = (ii-n == jj) ? 1. : 0.;
				}
			}
		}
	}
	// At this point R is correct on processor 0
	// Broadcast R and its part of the Q matrix
	if (mpi_size > 1) {
		for (blevel = 1 << (nlevels-1),mask=blevel-1,ilevel=nlevels-1; blevel >= 1; blevel>>=1,mask>>=1,--ilevel) {
			if ( ((mpi_rank^0)&mask) == 0 ) {
				// Obtain Q2i for this level - use C as buffer
				for (ii=0; ii<n2; ++ii)
					for (jj=0; jj<n; ++jj)
						AC_MAT(C,n,ii,jj) = AC_MAT(Q2l,n,ii+ilevel*n2,jj);
				// Multiply by QW either set to identity or allocated to a value
				// Store into Q2i
				cmatmul(Q2i,C,QW,n2,n,n);
				// Communications scheme
				prank = mpi_rank^blevel;
				if ( ((mpi_rank^0)&blevel)) {
					if (prank < mpi_size) { // Receive
						MPI_Recv(C,n2*n,MPI_C_FLOAT_COMPLEX,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
						// Recover R from the upper part of C and QW from the lower part
						for (ii=0; ii<n; ++ii)
							for (jj=0; jj<n; ++jj) {
								AC_MAT(R,n,ii,jj)  = AC_MAT(C,n,ii,jj);
								AC_MAT(QW,n,ii,jj) = AC_MAT(C,n,ii+n,jj);
							}
					}
				} else {
					if (prank < mpi_size) { // Send C
						// Set up C matrix for sending
						// Store R in the upper part and Q2i on the lower part
						// Store Q2i of this rank to QW
						for(ii=0;ii<n;++ii)
							for(jj=ii;jj<n;++jj) {
								AC_MAT(C,n,ii,jj)   = AC_MAT(R,n,ii,jj);
								AC_MAT(C,n,ii+n,jj) = AC_MAT(Q2i,n,ii+n,jj);
								AC_MAT(QW,n,ii,jj)  = AC_MAT(Q2i,n,ii,jj);
							}
						MPI_Send(C,n2*n,MPI_C_FLOAT_COMPLEX,prank,0,MPI_COMM_WORLD);
					}
				}
			}
		}
	}
	// Free memory
	free(Q2i); free(Q2l); free(C);
	// Multiply Q1i and QW to obtain Qi
	cmatmul(Qi,Q1i,QW,m,n,n);
	free(Q1i); free(QW);
	return info;
}

int ztsqr(dcomplex_t *Qi, dcomplex_t *R, dcomplex_t *Ai, const int m, const int n) {
	/*
		Single value decomposition (SVD) using TSQR algorithm from
		J. Demmel, L. Grigori, M. Hoemmen, and J. Langou, ‘Communication-optimal Parallel
		and Sequential QR and LU Factorizations’, SIAM J. Sci. Comput.,
		vol. 34, no. 1, pp. A206–A239, Jan. 2012,

		doi: 10.1137/080731992.

		Ai(m,n)  data matrix dispersed on each processor.

		Qi(m,n)  Q matrix per processor.
		R(n,n)   R matrix.
	*/
	int info = 0, ii, jj, n2 = n*2, ilevel, blevel, mask, empty;
	int mpi_rank, mpi_size;
	dcomplex_t *Q1i, *Q2i, *Q2l, *QW, *C;
	// Recover rank and size
	MPI_Comm_rank(MPI_COMM_WORLD,&mpi_rank);
	MPI_Comm_size(MPI_COMM_WORLD,&mpi_size);
	// Memory allocation
	Q1i = (dcomplex_t*)malloc(m*n*sizeof(dcomplex_t));
	Q2i = (dcomplex_t*)malloc(n2*n*sizeof(dcomplex_t));
	QW  = (dcomplex_t*)malloc(n*n*sizeof(dcomplex_t));
	C   = (dcomplex_t*)malloc(n2*n*sizeof(dcomplex_t));
	// Preallocate QW to identity
	memset(QW,0.,n*n*sizeof(dcomplex_t));
	for (ii=0; ii<n; ++ii)
		AC_MAT(QW,n,ii,ii) = 1. + 0.*I;
	// Algorithm 1 from Demmel et al (2012)
	// 1: QR Factorization on Ai to obtain Q1i and Ri
	info = zqr(Q1i,R,Ai,m,n); if (!(info==0)) return info;
	// Reduction, every processor sends R and computes V2i
	int next_power = nextPowerOf2(mpi_size);
	int nlevels    = (int)(log2(next_power));
	int prank;
	Q2l = (dcomplex_t*)malloc(nlevels*n2*n*sizeof(dcomplex_t));
	for (blevel=1,ilevel=0; blevel < next_power; blevel<<=1,++ilevel) {
		// Store R in the upper part of the C matrix
		for (ii=0; ii<n; ++ii)
			for (jj=0; jj<n; ++jj)
				AC_MAT(C,n,ii,jj) = AC_MAT(R,n,ii,jj);
		// Decide who sends and who receives, use R as buffer
		prank = mpi_rank^blevel;
		if (mpi_rank&blevel) {
			if (prank < mpi_size) MPI_Send(R,n*n,MPI_C_DOUBLE_COMPLEX,prank,0,MPI_COMM_WORLD);
		} else {
			// Receive R
			if (prank < mpi_size) {
				// Check whether this rank and the ranks it received from hold no rows (empty partitions, zero R)
				for (ii=0,empty=1; ii<n*n && empty; ++ii) empty = (R[ii] == 0.);
				MPI_Recv(R,n*n,MPI_C_DOUBLE_COMPLEX,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
				if (!empty) {
					// Store R in the lower part of the C matrix
					for (ii=0; ii<n; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(C,n,ii+n,jj) = AC_MAT(R,n,ii,jj);
					// 2: QR from the C matrix, reuse C and R
					info = zqr(Q2i,R,C,n2,n); if (!(info==0)) return info;
					// Store Q2i from this level
//					zmatmul(Q2i,C,QW,n2,n,n);
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = AC_MAT(Q2i,n,ii,jj);
				} else {
					// Keep the partner's R and pass all of Q to it, Q2i = [0; I]. The QR of [0; R]
					// would lose the orthonormality of Q when A is rank deficient
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = (ii-n == jj) ? 1. : 0.;
				}
			}
		}
	}
	// At this point R is correct on processor 0
	// Broadcast R and its part of the Q matrix
	if (mpi_size > 1) {
		for (blevel = 1 << (nlevels-1),mask=blevel-1,ilevel=nlevels-1; blevel >= 1; blevel>>=1,mask>>=1,--ilevel) {
			if ( ((mpi_rank^0)&mask) == 0 ) {
				// Obtain Q2i for this level - use C as buffer
				for (ii=0; ii<n2; ++ii)
					for (jj=0; jj<n; ++jj)
						AC_MAT(C,n,ii,jj) = AC_MAT(Q2l,n,ii+ilevel*n2,jj);
				// Multiply by QW either set to identity or allocated to a value
				// Store into Q2i
				zmatmul(Q2i,C,QW,n2,n,n);
				// Communications scheme
				prank = mpi_rank^blevel;
				if ( ((mpi_rank^0)&blevel)) {
					if (prank < mpi_size) { // Receive
						MPI_Recv(C,n2*n,MPI_C_DOUBLE_COMPLEX,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
						// Recover R from the upper part of C and QW from the lower part
						for (ii=0; ii<n; ++ii)
							for (jj=0; jj<n; ++jj) {
								AC_MAT(R,n,ii,jj)  = AC_MAT(C,n,ii,jj);
								AC_MAT(QW,n,ii,jj) = AC_MAT(C,n,ii+n,jj);
							}
					}
				} else {
					if (prank < mpi_size) { // Send C
						// Set up C matrix for sending
						// Store R in the upper part and Q2i on the lower part
						// Store Q2i of this rank to QW
						for(ii=0;ii<n;++ii)
							for(jj=ii;jj<n;++jj) {
								AC_MAT(C,n,ii,jj)   = AC_MAT(R,n,ii,jj);
								AC_MAT(C,n,ii+n,jj) = AC_MAT(Q2i,n,ii+n,jj);
								AC_MAT(QW,n,ii,jj)  = AC_MAT(Q2i,n,ii,jj);
							}
						MPI_Send(C,n2*n,MPI_C_DOUBLE_COMPLEX,prank,0,MPI_COMM_WORLD);
					}
				}
			}
		}
	}
	// Free memory
	free(Q2i); free(Q2l); free(C);
	// Multiply Q1i and QW to obtain Qi
	zmatmul(Qi,Q1i,QW,m,n,n);
	free(Q1i); free(QW);
	return info;
}

// Bytes of the row blocks that the in-place TSQR factorizes and multiplies one at a time,
// QR_INPLACE_BLOCK_BYTES of the Python version (128 MiB)
#define QR_INPLACE_BLOCK_BYTES 134217728L
// Row bound k of the blocks of the in-place TSQR: the m rows split as evenly as possible
#define TSQR_BLOCK_BOUND(k,m,nb) (((long)(k)*(long)(m))/(long)(nb))

int tsqr_inplace_nblocks(const int m, const int n, const int itemsize, int block_rows) {
	/*
		Number of row blocks of the in-place TSQR, the same as tsqr_inplace_blocks of the
		Python version: the m rows split into blocks of at least block_rows rows, and at
		least n rows; 0 picks the rows of QR_INPLACE_BLOCK_BYTES.
	*/
	long rowbytes = (long)n*itemsize;
	if (rowbytes < 1) rowbytes = 1;
	if (block_rows <= 0) block_rows = (int)((QR_INPLACE_BLOCK_BYTES + rowbytes - 1)/rowbytes);
	if (block_rows < n)  block_rows = n;
	if (block_rows < 1)  block_rows = 1;
	return (m/block_rows > 1) ? m/block_rows : 1;
}

int stsqr_inplace(float *Ai, float *R, const int m, const int n, const int block_rows) {
	/*
		Parallel tall and skinny QR factorization that writes Q over A: the TSQR of
		stsqr (Algorithm 1 of Demmel et al. 2012, same reduction tree, empty
		partitions and signs), where each rank factorizes its rows in blocks
		(the QR of every block, then the QR of their stacked R) and writes Q over A,
		block by block. Besides A it needs about three blocks and some small matrices.

		With a single block on each rank, Q and R are bitwise those of stsqr.

		Ai(m,n)     data matrix dispersed on each processor, overwritten with Q.
		R(n,n)      R matrix.
		block_rows  rows of a block (at least n); 0 picks the rows of QR_INPLACE_BLOCK_BYTES.
	*/
	int info = 0, ii, jj, kk, n2 = n*2, ilevel, blevel, mask, empty;
	int mpi_rank, mpi_size, nblocks, mb, mbmax;
	long b0, b1;
	size_t nn = (size_t)n*n;
	float *Q1b, *Rs, *Q2s = NULL, *Q2i, *Q2l, *QW, *C, *W, *T;
	// Recover rank and size
	MPI_Comm_rank(MPI_COMM_WORLD,&mpi_rank);
	MPI_Comm_size(MPI_COMM_WORLD,&mpi_size);
	// Blocks of rows of this rank
	nblocks = tsqr_inplace_nblocks(m,n,(int)sizeof(float),block_rows);
	for (kk=0,mbmax=0; kk<nblocks; ++kk) {
		b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks);
		if ((int)(b1-b0) > mbmax) mbmax = (int)(b1-b0);
	}
	// Memory allocation
	Q2i = (float*)malloc((size_t)n2*n*sizeof(float));
	QW  = (float*)malloc(nn*sizeof(float));
	C   = (float*)malloc((size_t)n2*n*sizeof(float));
	// Preallocate QW to identity
	memset(QW,0.,nn*sizeof(float));
	for (ii=0; ii<n; ++ii)
		AC_MAT(QW,n,ii,ii) = 1.;
	// 1: QR factorization of the rows of this rank, block by block, written over Ai
	if (nblocks == 1) {
		if (m > 0) {
			Q1b  = (float*)malloc((size_t)m*n*sizeof(float));
			info = sqr(Q1b,R,Ai,m,n); if (!(info==0)) {free(Q1b); return info;}
			memcpy(Ai,Q1b,(size_t)m*n*sizeof(float));
			free(Q1b);
		} else {
			memset(R,0,nn*sizeof(float));
		}
	} else {
		Rs  = (float*)malloc((size_t)nblocks*nn*sizeof(float));
		Q1b = (float*)malloc((size_t)mbmax*n*sizeof(float));
		W   = (float*)malloc(nn*sizeof(float));
		for (kk=0; kk<nblocks; ++kk) {
			b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks); mb = (int)(b1-b0);
			info = sqr(Q1b,W,Ai+(size_t)b0*n,mb,n); if (!(info==0)) {free(Rs); free(Q1b); free(W); return info;}
			memcpy(Ai+(size_t)b0*n,Q1b,(size_t)mb*n*sizeof(float));
			memcpy(Rs+(size_t)kk*nn,W,nn*sizeof(float));
		}
		free(Q1b); free(W);
		// QR of the stacked R of the blocks: the R of this rank and a factor for each block
		Q2s  = (float*)malloc((size_t)nblocks*nn*sizeof(float));
		info = sqr(Q2s,R,Rs,nblocks*n,n); free(Rs); if (!(info==0)) {free(Q2s); return info;}
	}
	// 2: reduction of the R of the ranks along the binary tree, as in stsqr
	int next_power = nextPowerOf2(mpi_size);
	int nlevels    = (int)(log2(next_power));
	int prank;
	Q2l = (float*)malloc((size_t)nlevels*n2*n*sizeof(float));
	for (blevel=1,ilevel=0; blevel < next_power; blevel<<=1,++ilevel) {
		// Store R in the upper part of the C matrix
		for (ii=0; ii<n; ++ii)
			for (jj=0; jj<n; ++jj)
				AC_MAT(C,n,ii,jj) = AC_MAT(R,n,ii,jj);
		// Decide who sends and who receives, use R as buffer
		prank = mpi_rank^blevel;
		if (mpi_rank&blevel) {
			if (prank < mpi_size) MPI_Send(R,n*n,MPI_FLOAT,prank,0,MPI_COMM_WORLD);
		} else {
			// Receive R
			if (prank < mpi_size) {
				// Check whether this rank and the ranks it received from hold no rows (empty partitions, zero R)
				for (ii=0,empty=1; ii<n*n && empty; ++ii) empty = (R[ii] == 0.);
				MPI_Recv(R,n*n,MPI_FLOAT,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
				if (!empty) {
					// Store R in the lower part of the C matrix
					for (ii=0; ii<n; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(C,n,ii+n,jj) = AC_MAT(R,n,ii,jj);
					// QR from the C matrix, reuse C and R
					info = sqr(Q2i,R,C,n2,n); if (!(info==0)) return info;
					// Store Q2i from this level
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = AC_MAT(Q2i,n,ii,jj);
				} else {
					// Keep the partner's R and pass all of Q to it, Q2i = [0; I]
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = (ii-n == jj) ? 1. : 0.;
				}
			}
		}
	}
	// At this point R is correct on processor 0
	// Broadcast R and its part of the Q matrix
	if (mpi_size > 1) {
		for (blevel = 1 << (nlevels-1),mask=blevel-1,ilevel=nlevels-1; blevel >= 1; blevel>>=1,mask>>=1,--ilevel) {
			if ( ((mpi_rank^0)&mask) == 0 ) {
				// Obtain Q2i for this level - use C as buffer
				for (ii=0; ii<n2; ++ii)
					for (jj=0; jj<n; ++jj)
						AC_MAT(C,n,ii,jj) = AC_MAT(Q2l,n,ii+ilevel*n2,jj);
				// Multiply by QW either set to identity or allocated to a value
				// Store into Q2i
				smatmul(Q2i,C,QW,n2,n,n);
				// Communications scheme
				prank = mpi_rank^blevel;
				if ( ((mpi_rank^0)&blevel)) {
					if (prank < mpi_size) { // Receive
						MPI_Recv(C,n2*n,MPI_FLOAT,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
						// Recover R from the upper part of C and QW from the lower part
						for (ii=0; ii<n; ++ii)
							for (jj=0; jj<n; ++jj) {
								AC_MAT(R,n,ii,jj)  = AC_MAT(C,n,ii,jj);
								AC_MAT(QW,n,ii,jj) = AC_MAT(C,n,ii+n,jj);
							}
					}
				} else {
					if (prank < mpi_size) { // Send C
						// Store R in the upper part and Q2i on the lower part
						// Store Q2i of this rank to QW
						for(ii=0;ii<n;++ii)
							for(jj=ii;jj<n;++jj) {
								AC_MAT(C,n,ii,jj)   = AC_MAT(R,n,ii,jj);
								AC_MAT(C,n,ii+n,jj) = AC_MAT(Q2i,n,ii+n,jj);
								AC_MAT(QW,n,ii,jj)  = AC_MAT(Q2i,n,ii,jj);
							}
						MPI_Send(C,n2*n,MPI_FLOAT,prank,0,MPI_COMM_WORLD);
					}
				}
			}
		}
	}
	free(Q2i); free(Q2l); free(C);
	// 3: Q of this rank, Qi = Q1i QW, written over Ai block by block. With several blocks
	// the factor of block k is its part of the QR of the stacked R, times QW
	if (nblocks == 1) {
		if (mpi_size > 1 && m > 0) {
			T = (float*)malloc((size_t)m*n*sizeof(float));
			smatmul(T,Ai,QW,m,n,n);
			memcpy(Ai,T,(size_t)m*n*sizeof(float));
			free(T);
		}
	} else {
		W = (float*)malloc(nn*sizeof(float));
		T = (float*)malloc((size_t)mbmax*n*sizeof(float));
		for (kk=0; kk<nblocks; ++kk) {
			b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks); mb = (int)(b1-b0);
			smatmul(W,Q2s+(size_t)kk*nn,QW,n,n,n);
			smatmul(T,Ai+(size_t)b0*n,W,mb,n,n);
			memcpy(Ai+(size_t)b0*n,T,(size_t)mb*n*sizeof(float));
		}
		free(W); free(T); free(Q2s);
	}
	free(QW);
	return info;
}

int dtsqr_inplace(double *Ai, double *R, const int m, const int n, const int block_rows) {
	/*
		Parallel tall and skinny QR factorization that writes Q over A: the TSQR of
		dtsqr (Algorithm 1 of Demmel et al. 2012, same reduction tree, empty
		partitions and signs), where each rank factorizes its rows in blocks
		(the QR of every block, then the QR of their stacked R) and writes Q over A,
		block by block. Besides A it needs about three blocks and some small matrices.

		With a single block on each rank, Q and R are bitwise those of dtsqr.

		Ai(m,n)     data matrix dispersed on each processor, overwritten with Q.
		R(n,n)      R matrix.
		block_rows  rows of a block (at least n); 0 picks the rows of QR_INPLACE_BLOCK_BYTES.
	*/
	int info = 0, ii, jj, kk, n2 = n*2, ilevel, blevel, mask, empty;
	int mpi_rank, mpi_size, nblocks, mb, mbmax;
	long b0, b1;
	size_t nn = (size_t)n*n;
	double *Q1b, *Rs, *Q2s = NULL, *Q2i, *Q2l, *QW, *C, *W, *T;
	// Recover rank and size
	MPI_Comm_rank(MPI_COMM_WORLD,&mpi_rank);
	MPI_Comm_size(MPI_COMM_WORLD,&mpi_size);
	// Blocks of rows of this rank
	nblocks = tsqr_inplace_nblocks(m,n,(int)sizeof(double),block_rows);
	for (kk=0,mbmax=0; kk<nblocks; ++kk) {
		b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks);
		if ((int)(b1-b0) > mbmax) mbmax = (int)(b1-b0);
	}
	// Memory allocation
	Q2i = (double*)malloc((size_t)n2*n*sizeof(double));
	QW  = (double*)malloc(nn*sizeof(double));
	C   = (double*)malloc((size_t)n2*n*sizeof(double));
	// Preallocate QW to identity
	memset(QW,0.,nn*sizeof(double));
	for (ii=0; ii<n; ++ii)
		AC_MAT(QW,n,ii,ii) = 1.;
	// 1: QR factorization of the rows of this rank, block by block, written over Ai
	if (nblocks == 1) {
		if (m > 0) {
			Q1b  = (double*)malloc((size_t)m*n*sizeof(double));
			info = dqr(Q1b,R,Ai,m,n); if (!(info==0)) {free(Q1b); return info;}
			memcpy(Ai,Q1b,(size_t)m*n*sizeof(double));
			free(Q1b);
		} else {
			memset(R,0,nn*sizeof(double));
		}
	} else {
		Rs  = (double*)malloc((size_t)nblocks*nn*sizeof(double));
		Q1b = (double*)malloc((size_t)mbmax*n*sizeof(double));
		W   = (double*)malloc(nn*sizeof(double));
		for (kk=0; kk<nblocks; ++kk) {
			b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks); mb = (int)(b1-b0);
			info = dqr(Q1b,W,Ai+(size_t)b0*n,mb,n); if (!(info==0)) {free(Rs); free(Q1b); free(W); return info;}
			memcpy(Ai+(size_t)b0*n,Q1b,(size_t)mb*n*sizeof(double));
			memcpy(Rs+(size_t)kk*nn,W,nn*sizeof(double));
		}
		free(Q1b); free(W);
		// QR of the stacked R of the blocks: the R of this rank and a factor for each block
		Q2s  = (double*)malloc((size_t)nblocks*nn*sizeof(double));
		info = dqr(Q2s,R,Rs,nblocks*n,n); free(Rs); if (!(info==0)) {free(Q2s); return info;}
	}
	// 2: reduction of the R of the ranks along the binary tree, as in dtsqr
	int next_power = nextPowerOf2(mpi_size);
	int nlevels    = (int)(log2(next_power));
	int prank;
	Q2l = (double*)malloc((size_t)nlevels*n2*n*sizeof(double));
	for (blevel=1,ilevel=0; blevel < next_power; blevel<<=1,++ilevel) {
		// Store R in the upper part of the C matrix
		for (ii=0; ii<n; ++ii)
			for (jj=0; jj<n; ++jj)
				AC_MAT(C,n,ii,jj) = AC_MAT(R,n,ii,jj);
		// Decide who sends and who receives, use R as buffer
		prank = mpi_rank^blevel;
		if (mpi_rank&blevel) {
			if (prank < mpi_size) MPI_Send(R,n*n,MPI_DOUBLE,prank,0,MPI_COMM_WORLD);
		} else {
			// Receive R
			if (prank < mpi_size) {
				// Check whether this rank and the ranks it received from hold no rows (empty partitions, zero R)
				for (ii=0,empty=1; ii<n*n && empty; ++ii) empty = (R[ii] == 0.);
				MPI_Recv(R,n*n,MPI_DOUBLE,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
				if (!empty) {
					// Store R in the lower part of the C matrix
					for (ii=0; ii<n; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(C,n,ii+n,jj) = AC_MAT(R,n,ii,jj);
					// QR from the C matrix, reuse C and R
					info = dqr(Q2i,R,C,n2,n); if (!(info==0)) return info;
					// Store Q2i from this level
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = AC_MAT(Q2i,n,ii,jj);
				} else {
					// Keep the partner's R and pass all of Q to it, Q2i = [0; I]
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = (ii-n == jj) ? 1. : 0.;
				}
			}
		}
	}
	// At this point R is correct on processor 0
	// Broadcast R and its part of the Q matrix
	if (mpi_size > 1) {
		for (blevel = 1 << (nlevels-1),mask=blevel-1,ilevel=nlevels-1; blevel >= 1; blevel>>=1,mask>>=1,--ilevel) {
			if ( ((mpi_rank^0)&mask) == 0 ) {
				// Obtain Q2i for this level - use C as buffer
				for (ii=0; ii<n2; ++ii)
					for (jj=0; jj<n; ++jj)
						AC_MAT(C,n,ii,jj) = AC_MAT(Q2l,n,ii+ilevel*n2,jj);
				// Multiply by QW either set to identity or allocated to a value
				// Store into Q2i
				dmatmul(Q2i,C,QW,n2,n,n);
				// Communications scheme
				prank = mpi_rank^blevel;
				if ( ((mpi_rank^0)&blevel)) {
					if (prank < mpi_size) { // Receive
						MPI_Recv(C,n2*n,MPI_DOUBLE,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
						// Recover R from the upper part of C and QW from the lower part
						for (ii=0; ii<n; ++ii)
							for (jj=0; jj<n; ++jj) {
								AC_MAT(R,n,ii,jj)  = AC_MAT(C,n,ii,jj);
								AC_MAT(QW,n,ii,jj) = AC_MAT(C,n,ii+n,jj);
							}
					}
				} else {
					if (prank < mpi_size) { // Send C
						// Store R in the upper part and Q2i on the lower part
						// Store Q2i of this rank to QW
						for(ii=0;ii<n;++ii)
							for(jj=ii;jj<n;++jj) {
								AC_MAT(C,n,ii,jj)   = AC_MAT(R,n,ii,jj);
								AC_MAT(C,n,ii+n,jj) = AC_MAT(Q2i,n,ii+n,jj);
								AC_MAT(QW,n,ii,jj)  = AC_MAT(Q2i,n,ii,jj);
							}
						MPI_Send(C,n2*n,MPI_DOUBLE,prank,0,MPI_COMM_WORLD);
					}
				}
			}
		}
	}
	free(Q2i); free(Q2l); free(C);
	// 3: Q of this rank, Qi = Q1i QW, written over Ai block by block. With several blocks
	// the factor of block k is its part of the QR of the stacked R, times QW
	if (nblocks == 1) {
		if (mpi_size > 1 && m > 0) {
			T = (double*)malloc((size_t)m*n*sizeof(double));
			dmatmul(T,Ai,QW,m,n,n);
			memcpy(Ai,T,(size_t)m*n*sizeof(double));
			free(T);
		}
	} else {
		W = (double*)malloc(nn*sizeof(double));
		T = (double*)malloc((size_t)mbmax*n*sizeof(double));
		for (kk=0; kk<nblocks; ++kk) {
			b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks); mb = (int)(b1-b0);
			dmatmul(W,Q2s+(size_t)kk*nn,QW,n,n,n);
			dmatmul(T,Ai+(size_t)b0*n,W,mb,n,n);
			memcpy(Ai+(size_t)b0*n,T,(size_t)mb*n*sizeof(double));
		}
		free(W); free(T); free(Q2s);
	}
	free(QW);
	return info;
}

int ctsqr_inplace(scomplex_t *Ai, scomplex_t *R, const int m, const int n, const int block_rows) {
	/*
		Parallel tall and skinny QR factorization that writes Q over A: the TSQR of
		ctsqr (Algorithm 1 of Demmel et al. 2012, same reduction tree, empty
		partitions and signs), where each rank factorizes its rows in blocks
		(the QR of every block, then the QR of their stacked R) and writes Q over A,
		block by block. Besides A it needs about three blocks and some small matrices.

		With a single block on each rank, Q and R are bitwise those of ctsqr.

		Ai(m,n)     data matrix dispersed on each processor, overwritten with Q.
		R(n,n)      R matrix.
		block_rows  rows of a block (at least n); 0 picks the rows of QR_INPLACE_BLOCK_BYTES.
	*/
	int info = 0, ii, jj, kk, n2 = n*2, ilevel, blevel, mask, empty;
	int mpi_rank, mpi_size, nblocks, mb, mbmax;
	long b0, b1;
	size_t nn = (size_t)n*n;
	scomplex_t *Q1b, *Rs, *Q2s = NULL, *Q2i, *Q2l, *QW, *C, *W, *T;
	// Recover rank and size
	MPI_Comm_rank(MPI_COMM_WORLD,&mpi_rank);
	MPI_Comm_size(MPI_COMM_WORLD,&mpi_size);
	// Blocks of rows of this rank
	nblocks = tsqr_inplace_nblocks(m,n,(int)sizeof(scomplex_t),block_rows);
	for (kk=0,mbmax=0; kk<nblocks; ++kk) {
		b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks);
		if ((int)(b1-b0) > mbmax) mbmax = (int)(b1-b0);
	}
	// Memory allocation
	Q2i = (scomplex_t*)malloc((size_t)n2*n*sizeof(scomplex_t));
	QW  = (scomplex_t*)malloc(nn*sizeof(scomplex_t));
	C   = (scomplex_t*)malloc((size_t)n2*n*sizeof(scomplex_t));
	// Preallocate QW to identity
	memset(QW,0.,nn*sizeof(scomplex_t));
	for (ii=0; ii<n; ++ii)
		AC_MAT(QW,n,ii,ii) = 1. + 0.*I;
	// 1: QR factorization of the rows of this rank, block by block, written over Ai
	if (nblocks == 1) {
		if (m > 0) {
			Q1b  = (scomplex_t*)malloc((size_t)m*n*sizeof(scomplex_t));
			info = cqr(Q1b,R,Ai,m,n); if (!(info==0)) {free(Q1b); return info;}
			memcpy(Ai,Q1b,(size_t)m*n*sizeof(scomplex_t));
			free(Q1b);
		} else {
			memset(R,0,nn*sizeof(scomplex_t));
		}
	} else {
		Rs  = (scomplex_t*)malloc((size_t)nblocks*nn*sizeof(scomplex_t));
		Q1b = (scomplex_t*)malloc((size_t)mbmax*n*sizeof(scomplex_t));
		W   = (scomplex_t*)malloc(nn*sizeof(scomplex_t));
		for (kk=0; kk<nblocks; ++kk) {
			b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks); mb = (int)(b1-b0);
			info = cqr(Q1b,W,Ai+(size_t)b0*n,mb,n); if (!(info==0)) {free(Rs); free(Q1b); free(W); return info;}
			memcpy(Ai+(size_t)b0*n,Q1b,(size_t)mb*n*sizeof(scomplex_t));
			memcpy(Rs+(size_t)kk*nn,W,nn*sizeof(scomplex_t));
		}
		free(Q1b); free(W);
		// QR of the stacked R of the blocks: the R of this rank and a factor for each block
		Q2s  = (scomplex_t*)malloc((size_t)nblocks*nn*sizeof(scomplex_t));
		info = cqr(Q2s,R,Rs,nblocks*n,n); free(Rs); if (!(info==0)) {free(Q2s); return info;}
	}
	// 2: reduction of the R of the ranks along the binary tree, as in ctsqr
	int next_power = nextPowerOf2(mpi_size);
	int nlevels    = (int)(log2(next_power));
	int prank;
	Q2l = (scomplex_t*)malloc((size_t)nlevels*n2*n*sizeof(scomplex_t));
	for (blevel=1,ilevel=0; blevel < next_power; blevel<<=1,++ilevel) {
		// Store R in the upper part of the C matrix
		for (ii=0; ii<n; ++ii)
			for (jj=0; jj<n; ++jj)
				AC_MAT(C,n,ii,jj) = AC_MAT(R,n,ii,jj);
		// Decide who sends and who receives, use R as buffer
		prank = mpi_rank^blevel;
		if (mpi_rank&blevel) {
			if (prank < mpi_size) MPI_Send(R,n*n,MPI_C_FLOAT_COMPLEX,prank,0,MPI_COMM_WORLD);
		} else {
			// Receive R
			if (prank < mpi_size) {
				// Check whether this rank and the ranks it received from hold no rows (empty partitions, zero R)
				for (ii=0,empty=1; ii<n*n && empty; ++ii) empty = (R[ii] == 0.);
				MPI_Recv(R,n*n,MPI_C_FLOAT_COMPLEX,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
				if (!empty) {
					// Store R in the lower part of the C matrix
					for (ii=0; ii<n; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(C,n,ii+n,jj) = AC_MAT(R,n,ii,jj);
					// QR from the C matrix, reuse C and R
					info = cqr(Q2i,R,C,n2,n); if (!(info==0)) return info;
					// Store Q2i from this level
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = AC_MAT(Q2i,n,ii,jj);
				} else {
					// Keep the partner's R and pass all of Q to it, Q2i = [0; I]
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = (ii-n == jj) ? 1. : 0.;
				}
			}
		}
	}
	// At this point R is correct on processor 0
	// Broadcast R and its part of the Q matrix
	if (mpi_size > 1) {
		for (blevel = 1 << (nlevels-1),mask=blevel-1,ilevel=nlevels-1; blevel >= 1; blevel>>=1,mask>>=1,--ilevel) {
			if ( ((mpi_rank^0)&mask) == 0 ) {
				// Obtain Q2i for this level - use C as buffer
				for (ii=0; ii<n2; ++ii)
					for (jj=0; jj<n; ++jj)
						AC_MAT(C,n,ii,jj) = AC_MAT(Q2l,n,ii+ilevel*n2,jj);
				// Multiply by QW either set to identity or allocated to a value
				// Store into Q2i
				cmatmul(Q2i,C,QW,n2,n,n);
				// Communications scheme
				prank = mpi_rank^blevel;
				if ( ((mpi_rank^0)&blevel)) {
					if (prank < mpi_size) { // Receive
						MPI_Recv(C,n2*n,MPI_C_FLOAT_COMPLEX,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
						// Recover R from the upper part of C and QW from the lower part
						for (ii=0; ii<n; ++ii)
							for (jj=0; jj<n; ++jj) {
								AC_MAT(R,n,ii,jj)  = AC_MAT(C,n,ii,jj);
								AC_MAT(QW,n,ii,jj) = AC_MAT(C,n,ii+n,jj);
							}
					}
				} else {
					if (prank < mpi_size) { // Send C
						// Store R in the upper part and Q2i on the lower part
						// Store Q2i of this rank to QW
						for(ii=0;ii<n;++ii)
							for(jj=ii;jj<n;++jj) {
								AC_MAT(C,n,ii,jj)   = AC_MAT(R,n,ii,jj);
								AC_MAT(C,n,ii+n,jj) = AC_MAT(Q2i,n,ii+n,jj);
								AC_MAT(QW,n,ii,jj)  = AC_MAT(Q2i,n,ii,jj);
							}
						MPI_Send(C,n2*n,MPI_C_FLOAT_COMPLEX,prank,0,MPI_COMM_WORLD);
					}
				}
			}
		}
	}
	free(Q2i); free(Q2l); free(C);
	// 3: Q of this rank, Qi = Q1i QW, written over Ai block by block. With several blocks
	// the factor of block k is its part of the QR of the stacked R, times QW
	if (nblocks == 1) {
		if (mpi_size > 1 && m > 0) {
			T = (scomplex_t*)malloc((size_t)m*n*sizeof(scomplex_t));
			cmatmul(T,Ai,QW,m,n,n);
			memcpy(Ai,T,(size_t)m*n*sizeof(scomplex_t));
			free(T);
		}
	} else {
		W = (scomplex_t*)malloc(nn*sizeof(scomplex_t));
		T = (scomplex_t*)malloc((size_t)mbmax*n*sizeof(scomplex_t));
		for (kk=0; kk<nblocks; ++kk) {
			b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks); mb = (int)(b1-b0);
			cmatmul(W,Q2s+(size_t)kk*nn,QW,n,n,n);
			cmatmul(T,Ai+(size_t)b0*n,W,mb,n,n);
			memcpy(Ai+(size_t)b0*n,T,(size_t)mb*n*sizeof(scomplex_t));
		}
		free(W); free(T); free(Q2s);
	}
	free(QW);
	return info;
}

int ztsqr_inplace(dcomplex_t *Ai, dcomplex_t *R, const int m, const int n, const int block_rows) {
	/*
		Parallel tall and skinny QR factorization that writes Q over A: the TSQR of
		ztsqr (Algorithm 1 of Demmel et al. 2012, same reduction tree, empty
		partitions and signs), where each rank factorizes its rows in blocks
		(the QR of every block, then the QR of their stacked R) and writes Q over A,
		block by block. Besides A it needs about three blocks and some small matrices.

		With a single block on each rank, Q and R are bitwise those of ztsqr.

		Ai(m,n)     data matrix dispersed on each processor, overwritten with Q.
		R(n,n)      R matrix.
		block_rows  rows of a block (at least n); 0 picks the rows of QR_INPLACE_BLOCK_BYTES.
	*/
	int info = 0, ii, jj, kk, n2 = n*2, ilevel, blevel, mask, empty;
	int mpi_rank, mpi_size, nblocks, mb, mbmax;
	long b0, b1;
	size_t nn = (size_t)n*n;
	dcomplex_t *Q1b, *Rs, *Q2s = NULL, *Q2i, *Q2l, *QW, *C, *W, *T;
	// Recover rank and size
	MPI_Comm_rank(MPI_COMM_WORLD,&mpi_rank);
	MPI_Comm_size(MPI_COMM_WORLD,&mpi_size);
	// Blocks of rows of this rank
	nblocks = tsqr_inplace_nblocks(m,n,(int)sizeof(dcomplex_t),block_rows);
	for (kk=0,mbmax=0; kk<nblocks; ++kk) {
		b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks);
		if ((int)(b1-b0) > mbmax) mbmax = (int)(b1-b0);
	}
	// Memory allocation
	Q2i = (dcomplex_t*)malloc((size_t)n2*n*sizeof(dcomplex_t));
	QW  = (dcomplex_t*)malloc(nn*sizeof(dcomplex_t));
	C   = (dcomplex_t*)malloc((size_t)n2*n*sizeof(dcomplex_t));
	// Preallocate QW to identity
	memset(QW,0.,nn*sizeof(dcomplex_t));
	for (ii=0; ii<n; ++ii)
		AC_MAT(QW,n,ii,ii) = 1. + 0.*I;
	// 1: QR factorization of the rows of this rank, block by block, written over Ai
	if (nblocks == 1) {
		if (m > 0) {
			Q1b  = (dcomplex_t*)malloc((size_t)m*n*sizeof(dcomplex_t));
			info = zqr(Q1b,R,Ai,m,n); if (!(info==0)) {free(Q1b); return info;}
			memcpy(Ai,Q1b,(size_t)m*n*sizeof(dcomplex_t));
			free(Q1b);
		} else {
			memset(R,0,nn*sizeof(dcomplex_t));
		}
	} else {
		Rs  = (dcomplex_t*)malloc((size_t)nblocks*nn*sizeof(dcomplex_t));
		Q1b = (dcomplex_t*)malloc((size_t)mbmax*n*sizeof(dcomplex_t));
		W   = (dcomplex_t*)malloc(nn*sizeof(dcomplex_t));
		for (kk=0; kk<nblocks; ++kk) {
			b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks); mb = (int)(b1-b0);
			info = zqr(Q1b,W,Ai+(size_t)b0*n,mb,n); if (!(info==0)) {free(Rs); free(Q1b); free(W); return info;}
			memcpy(Ai+(size_t)b0*n,Q1b,(size_t)mb*n*sizeof(dcomplex_t));
			memcpy(Rs+(size_t)kk*nn,W,nn*sizeof(dcomplex_t));
		}
		free(Q1b); free(W);
		// QR of the stacked R of the blocks: the R of this rank and a factor for each block
		Q2s  = (dcomplex_t*)malloc((size_t)nblocks*nn*sizeof(dcomplex_t));
		info = zqr(Q2s,R,Rs,nblocks*n,n); free(Rs); if (!(info==0)) {free(Q2s); return info;}
	}
	// 2: reduction of the R of the ranks along the binary tree, as in ztsqr
	int next_power = nextPowerOf2(mpi_size);
	int nlevels    = (int)(log2(next_power));
	int prank;
	Q2l = (dcomplex_t*)malloc((size_t)nlevels*n2*n*sizeof(dcomplex_t));
	for (blevel=1,ilevel=0; blevel < next_power; blevel<<=1,++ilevel) {
		// Store R in the upper part of the C matrix
		for (ii=0; ii<n; ++ii)
			for (jj=0; jj<n; ++jj)
				AC_MAT(C,n,ii,jj) = AC_MAT(R,n,ii,jj);
		// Decide who sends and who receives, use R as buffer
		prank = mpi_rank^blevel;
		if (mpi_rank&blevel) {
			if (prank < mpi_size) MPI_Send(R,n*n,MPI_C_DOUBLE_COMPLEX,prank,0,MPI_COMM_WORLD);
		} else {
			// Receive R
			if (prank < mpi_size) {
				// Check whether this rank and the ranks it received from hold no rows (empty partitions, zero R)
				for (ii=0,empty=1; ii<n*n && empty; ++ii) empty = (R[ii] == 0.);
				MPI_Recv(R,n*n,MPI_C_DOUBLE_COMPLEX,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
				if (!empty) {
					// Store R in the lower part of the C matrix
					for (ii=0; ii<n; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(C,n,ii+n,jj) = AC_MAT(R,n,ii,jj);
					// QR from the C matrix, reuse C and R
					info = zqr(Q2i,R,C,n2,n); if (!(info==0)) return info;
					// Store Q2i from this level
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = AC_MAT(Q2i,n,ii,jj);
				} else {
					// Keep the partner's R and pass all of Q to it, Q2i = [0; I]
					for (ii=0; ii<n2; ++ii)
						for (jj=0; jj<n; ++jj)
							AC_MAT(Q2l,n,ii+ilevel*n2,jj) = (ii-n == jj) ? 1. : 0.;
				}
			}
		}
	}
	// At this point R is correct on processor 0
	// Broadcast R and its part of the Q matrix
	if (mpi_size > 1) {
		for (blevel = 1 << (nlevels-1),mask=blevel-1,ilevel=nlevels-1; blevel >= 1; blevel>>=1,mask>>=1,--ilevel) {
			if ( ((mpi_rank^0)&mask) == 0 ) {
				// Obtain Q2i for this level - use C as buffer
				for (ii=0; ii<n2; ++ii)
					for (jj=0; jj<n; ++jj)
						AC_MAT(C,n,ii,jj) = AC_MAT(Q2l,n,ii+ilevel*n2,jj);
				// Multiply by QW either set to identity or allocated to a value
				// Store into Q2i
				zmatmul(Q2i,C,QW,n2,n,n);
				// Communications scheme
				prank = mpi_rank^blevel;
				if ( ((mpi_rank^0)&blevel)) {
					if (prank < mpi_size) { // Receive
						MPI_Recv(C,n2*n,MPI_C_DOUBLE_COMPLEX,prank,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
						// Recover R from the upper part of C and QW from the lower part
						for (ii=0; ii<n; ++ii)
							for (jj=0; jj<n; ++jj) {
								AC_MAT(R,n,ii,jj)  = AC_MAT(C,n,ii,jj);
								AC_MAT(QW,n,ii,jj) = AC_MAT(C,n,ii+n,jj);
							}
					}
				} else {
					if (prank < mpi_size) { // Send C
						// Store R in the upper part and Q2i on the lower part
						// Store Q2i of this rank to QW
						for(ii=0;ii<n;++ii)
							for(jj=ii;jj<n;++jj) {
								AC_MAT(C,n,ii,jj)   = AC_MAT(R,n,ii,jj);
								AC_MAT(C,n,ii+n,jj) = AC_MAT(Q2i,n,ii+n,jj);
								AC_MAT(QW,n,ii,jj)  = AC_MAT(Q2i,n,ii,jj);
							}
						MPI_Send(C,n2*n,MPI_C_DOUBLE_COMPLEX,prank,0,MPI_COMM_WORLD);
					}
				}
			}
		}
	}
	free(Q2i); free(Q2l); free(C);
	// 3: Q of this rank, Qi = Q1i QW, written over Ai block by block. With several blocks
	// the factor of block k is its part of the QR of the stacked R, times QW
	if (nblocks == 1) {
		if (mpi_size > 1 && m > 0) {
			T = (dcomplex_t*)malloc((size_t)m*n*sizeof(dcomplex_t));
			zmatmul(T,Ai,QW,m,n,n);
			memcpy(Ai,T,(size_t)m*n*sizeof(dcomplex_t));
			free(T);
		}
	} else {
		W = (dcomplex_t*)malloc(nn*sizeof(dcomplex_t));
		T = (dcomplex_t*)malloc((size_t)mbmax*n*sizeof(dcomplex_t));
		for (kk=0; kk<nblocks; ++kk) {
			b0 = TSQR_BLOCK_BOUND(kk,m,nblocks); b1 = TSQR_BLOCK_BOUND(kk+1,m,nblocks); mb = (int)(b1-b0);
			zmatmul(W,Q2s+(size_t)kk*nn,QW,n,n,n);
			zmatmul(T,Ai+(size_t)b0*n,W,mb,n,n);
			memcpy(Ai+(size_t)b0*n,T,(size_t)mb*n*sizeof(dcomplex_t));
		}
		free(W); free(T); free(Q2s);
	}
	free(QW);
	return info;
}

int sqr_streaming(float *Qi, float *B, float *Y, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from 
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016). 
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.
		
		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)  
		B (r,n)
		
		Y(m,r) must be preallocated
	*/
	int info = 0;
	int ii   = 0;
	// Multiply per a random matrix
	float *omega; 
	omega = (float*)malloc(n*r*sizeof(float));
	srandom_matrix(omega,n,r,seed);
	smatmul(Y,Ai,omega,m,r,n);
	free(omega); 

	// Transpose A
	float *At;
	At = (float*)malloc(n*m*sizeof(float));
	stranspose(Ai,At,m,n);

	// Do power iterations
	float *R, *Q2;
	R  = (float*)malloc(r*r*sizeof(float));
	Q2 = (float*)malloc(n*r*sizeof(float));
	for(ii=0;ii<q;++ii){
		info = stsqr(Qi,R,Y,m,r);
		if (!(info==0)) {free(At); free(Q2); free(R); return info;}
		smatmulp(Q2,At,Qi,n,r,m);
		smatmul(Y,Ai,Q2,m,r,n);
	}
	free(At); free(Q2); 
	
	// Call TSQR routine with the results from the power iterations
	info = stsqr(Qi,R,Y,m,r);
	free(R);
	if (!(info==0)) return info;

	// Transpose Q
	float *Qt;
	Qt = (float*)malloc(r*m*sizeof(float));
	stranspose(Qi,Qt,m,r);

	// Compute B = Q.T x A
	smatmulp(B,Qt,Ai,r,n,m);
	free(Qt);
	
	return info;
}

int slocal_qr_streaming(float *Qi, float *B, float *Y, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from 
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016). 
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.
		
		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)  
		B (r,n)
		
		Y(m,r) must be preallocated
	*/
	int info = 0;
	int ii   = 0;
	// Multiply per a random matrix
	float *omega; 
	omega = (float*)malloc(n*r*sizeof(float));
	srandom_matrix(omega,n,r,seed);
	smatmul(Y,Ai,omega,m,r,n);
	free(omega); 

	// Transpose A
	float *At;
	At = (float*)malloc(n*m*sizeof(float));
	stranspose(Ai,At,m,n);

	// Do power iterations
	float *R, *Q2;
	R  = (float*)malloc(r*r*sizeof(float));
	Q2 = (float*)malloc(n*r*sizeof(float));
	for(ii=0;ii<q;++ii){
		info = sqr(Qi,R,Y,m,r);
		if (!(info==0)) {free(At); free(Q2); free(R); return info;}
		smatmul(Q2,At,Qi,n,r,m);
		smatmul(Y,Ai,Q2,m,r,n);
	}
	free(At); free(Q2); 
	
	// Call QR routine with the results from the power iterations
	info = sqr(Qi,R,Y,m,r);
	free(R);
	if (!(info==0)) return info;

	// Transpose Q
	float *Qt;
	Qt = (float*)malloc(r*m*sizeof(float));
	stranspose(Qi,Qt,m,r);

	// Compute B = Q.T x A
	smatmul(B,Qt,Ai,r,n,m);
	free(Qt);
	
	return info;
}

int srandomized_qr(float *Qi, float *B, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from 
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016). 
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.
		
		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)  
		B (r,n)  
	*/
	int info = 0;
	float *Y;
	Y = (float*)malloc(m*r*sizeof(float));
	
	// Call qr_streaming routine
	info = sqr_streaming(Qi,B,Y,Ai,m,n,r,q,seed);
	free(Y);

	return info;
}

int slocal_randomized_qr(float *Qi, float *B, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from 
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016). 
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.
		
		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)  
		B (r,n)  
	*/
	int info = 0;
	float *Y;
	Y = (float*)malloc(m*r*sizeof(float));
	
	// Call qr_streaming routine
	info = slocal_qr_streaming(Qi,B,Y,Ai,m,n,r,q,seed);
	free(Y);

	return info;
}

int sinit_randomized_qr(float *Qi, float *B, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		First block of a streaming randomized QR factorization: a randomized QR of the block, from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)
	*/
	return srandomized_qr(Qi,B,Ai,m,n,r,q,seed);
}

int supdate_randomized_qr(float *Q2, float *B2, float *Q1, float *B1, float *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed) {
	/*
		Update a streaming randomized QR factorization with a new block of columns, based on
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		The old data is only known through its projection Q1*B1, so the power iterations
		use A = [Q1*B1 | Ai], which stands for all the data so far:
			Y <- A*A^T*Y = Q1*(B1*B1^T)*(Q1^T*Y) + Ai*(Ai^T*Y)
		Iterating with Ai alone would converge to the modes of the new block, not of all the data.

		Ai(m,n)   new block of the data matrix dispersed on each processor.
		Q1(m,r)   current base dispersed on each processor.
		B1(r,n1)  current projection of the old data (the same on every processor).
		Q2(m,r)   new base.
		B2(r,n2)  projection of all the data, n2 = n1 + n.
	*/
	int info = 0;
	int ii   = 0;
	// Sketch Y = A*Omega = Q1*(B1*Omega_1) + Ai*Omega_2, with Omega(n2,r) split by rows
	float *omega, *Br, *Y, *aux;
	omega = (float*)malloc(n2*r*sizeof(float));
	Br    = (float*)malloc(r*r*sizeof(float));
	Y     = (float*)malloc(m*r*sizeof(float));
	aux   = (float*)malloc(m*r*sizeof(float));
	srandom_matrix(omega,n2,r,seed);
	smatmul(Br,B1,omega,r,r,n1);
	smatmul(Y,Q1,Br,m,r,r);
	smatmul(aux,Ai,omega+n1*r,m,r,n);
	for (ii = 0; ii < m*r; ++ii) Y[ii] += aux[ii];
	free(omega);

	// Power iterations on A*A^T
	float *R;
	R = (float*)malloc(r*r*sizeof(float));
	if (q > 0) {
		float *B1t, *BBt, *Q1t, *At, *Qy, *C, *O2;
		B1t = (float*)malloc(n1*r*sizeof(float));
		BBt = (float*)malloc(r*r*sizeof(float));
		Q1t = (float*)malloc(r*m*sizeof(float));
		At  = (float*)malloc(n*m*sizeof(float));
		Qy  = (float*)malloc(m*r*sizeof(float));
		C   = (float*)malloc(r*r*sizeof(float));
		O2  = (float*)malloc(n*r*sizeof(float));
		stranspose(B1,B1t,r,n1);
		smatmul(BBt,B1,B1t,r,r,n1);
		free(B1t);
		stranspose(Q1,Q1t,m,r);
		stranspose(Ai,At,m,n);
		for (ii = 0; ii < q && info == 0; ++ii) {
			info = stsqr(Qy,R,Y,m,r);
			// Old data: Q1*(B1*B1^T)*(Q1^T*Qy)
			smatmulp(C,Q1t,Qy,r,r,m);
			smatmul(Br,BBt,C,r,r,r);
			smatmul(Y,Q1,Br,m,r,r);
			// New block: Ai*(Ai^T*Qy)
			smatmulp(O2,At,Qy,n,r,m);
			smatmul(aux,Ai,O2,m,r,n);
			for (int jj = 0; jj < m*r; ++jj) Y[jj] += aux[jj];
		}
		free(BBt); free(Q1t); free(At); free(Qy); free(C); free(O2);
	}
	free(Br); free(aux);

	// New base
	if (info == 0) info = stsqr(Q2,R,Y,m,r);
	free(R); free(Y);
	if (!(info==0)) return info;

	// Transpose Q2t
	float *Q2t;
	Q2t = (float*)malloc(r*m*sizeof(float));
	stranspose(Q2,Q2t,m,r);

	//Compute B modifier Q2.T*Q1
	float *Q2Q1;
	Q2Q1 = (float*)malloc(r*r*sizeof(float));
	smatmulp(Q2Q1,Q2t,Q1,r,r,m);

	// Modify current B
	float *B2o;
	B2o = (float*)malloc(r*n1*sizeof(float));
	smatmul(B2o,Q2Q1,B1,r,n1,r);
	free(Q2Q1);

	// Compute new chunk of B = Q2.T x A
	float *B2n;
	B2n = (float*)malloc(r*n*sizeof(float));
	smatmulp(B2n,Q2t,Ai,r,n,m);
	free(Q2t);

	// Concatenate B2o and B2n
	for (int i = 0; i < r; ++i) {
		memcpy(B2+i*n2, B2o+i*n1, n1*sizeof(float));
		memcpy(B2+i*n2+n1, B2n+i*n, n*sizeof(float));
	}
	free(B2n); free(B2o);

	return info;
}

int dqr_streaming(double *Qi, double *B, double *Y, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from	
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016). 
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)  
		B (r,n)  

		Y(m,r) must be preallocated
	*/
	int info = 0;
	int ii   = 0;
	// Multiply per a random matrix
	double *omega;
	omega = (double*)malloc(n*r*sizeof(double));
	drandom_matrix(omega,n,r,seed);
	dmatmul(Y,Ai,omega,m,r,n);
	free(omega); 

	// Transpose A
	double *At;
	At = (double*)malloc(n*m*sizeof(double));
	dtranspose(Ai,At,m,n);

	// Do power iterations
	double *R, *Q2;
	R  = (double*)malloc(r*r*sizeof(double));
	Q2 = (double*)malloc(n*r*sizeof(double));
	for(ii=0;ii<q;++ii){
		info = dtsqr(Qi,R,Y,m,r);
		if (!(info==0)) {free(At); free(Q2); free(R); return info;}
		dmatmulp(Q2,At,Qi,n,r,m);
		dmatmul(Y,Ai,Q2,m,r,n);
	}
	free(At); free(Q2); 
	
	// Call TSQR routine with the results from the power iterations
	info = dtsqr(Qi,R,Y,m,r);
	free(R);
	if (!(info==0)) return info;

	// Transpose Q
	double *Qt;
	Qt = (double*)malloc(r*m*sizeof(double));
	dtranspose(Qi,Qt,m,r);

	// Compute B = Q.T x A
	dmatmulp(B,Qt,Ai,r,n,m);
	free(Qt);

	return info;
}

int dlocal_qr_streaming(double *Qi, double *B, double *Y, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from	
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016). 
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)  
		B (r,n)  

		Y(m,r) must be preallocated
	*/
	int info = 0;
	int ii   = 0;
	// Multiply per a random matrix
	double *omega;
	omega = (double*)malloc(n*r*sizeof(double));
	drandom_matrix(omega,n,r,seed);
	dmatmul(Y,Ai,omega,m,r,n);
	free(omega); 

	// Transpose A
	double *At;
	At = (double*)malloc(n*m*sizeof(double));
	dtranspose(Ai,At,m,n);

	// Do power iterations
	double *R, *Q2;
	R  = (double*)malloc(r*r*sizeof(double));
	Q2 = (double*)malloc(n*r*sizeof(double));
	for(ii=0;ii<q;++ii){
		info = dqr(Qi,R,Y,m,r);
		if (!(info==0)) {free(At); free(Q2); free(R); return info;}
		dmatmul(Q2,At,Qi,n,r,m);
		dmatmul(Y,Ai,Q2,m,r,n);
	}
	free(At); free(Q2); 
	
	// Call QR routine with the results from the power iterations
	info = dqr(Qi,R,Y,m,r);
	free(R);
	if (!(info==0)) return info;

	// Transpose Q
	double *Qt;
	Qt = (double*)malloc(r*m*sizeof(double));
	dtranspose(Qi,Qt,m,r);

	// Compute B = Q.T x A
	dmatmul(B,Qt,Ai,r,n,m);
	free(Qt);

	return info;
}

int drandomized_qr(double *Qi, double *B, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from	
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016). 
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)  
		B (r,n)  
	*/
	int info = 0;
	double *Y;
	Y = (double*)malloc(m*r*sizeof(double));
	
	// Call qr_streaming routine
	info = dqr_streaming(Qi,B,Y,Ai,m,n,r,q,seed);
	free(Y);

	return info;
}

int dlocal_randomized_qr(double *Qi, double *B, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from	
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016). 
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)  
		B (r,n)  
	*/
	int info = 0;
	double *Y;
	Y = (double*)malloc(m*r*sizeof(double));
	
	// Call qr_streaming routine
	info = dlocal_qr_streaming(Qi,B,Y,Ai,m,n,r,q,seed);
	free(Y);

	return info;
}

int dinit_randomized_qr(double *Qi, double *B, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		First block of a streaming randomized QR factorization: a randomized QR of the block, from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)
	*/
	return drandomized_qr(Qi,B,Ai,m,n,r,q,seed);
}

int dupdate_randomized_qr(double *Q2, double *B2, double *Q1, double *B1, double *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed) {
	/*
		Update a streaming randomized QR factorization with a new block of columns, based on
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		The old data is only known through its projection Q1*B1, so the power iterations
		use A = [Q1*B1 | Ai], which stands for all the data so far:
			Y <- A*A^T*Y = Q1*(B1*B1^T)*(Q1^T*Y) + Ai*(Ai^T*Y)
		Iterating with Ai alone would converge to the modes of the new block, not of all the data.

		Ai(m,n)   new block of the data matrix dispersed on each processor.
		Q1(m,r)   current base dispersed on each processor.
		B1(r,n1)  current projection of the old data (the same on every processor).
		Q2(m,r)   new base.
		B2(r,n2)  projection of all the data, n2 = n1 + n.
	*/
	int info = 0;
	int ii   = 0;
	// Sketch Y = A*Omega = Q1*(B1*Omega_1) + Ai*Omega_2, with Omega(n2,r) split by rows
	double *omega, *Br, *Y, *aux;
	omega = (double*)malloc(n2*r*sizeof(double));
	Br    = (double*)malloc(r*r*sizeof(double));
	Y     = (double*)malloc(m*r*sizeof(double));
	aux   = (double*)malloc(m*r*sizeof(double));
	drandom_matrix(omega,n2,r,seed);
	dmatmul(Br,B1,omega,r,r,n1);
	dmatmul(Y,Q1,Br,m,r,r);
	dmatmul(aux,Ai,omega+n1*r,m,r,n);
	for (ii = 0; ii < m*r; ++ii) Y[ii] += aux[ii];
	free(omega);

	// Power iterations on A*A^T
	double *R;
	R = (double*)malloc(r*r*sizeof(double));
	if (q > 0) {
		double *B1t, *BBt, *Q1t, *At, *Qy, *C, *O2;
		B1t = (double*)malloc(n1*r*sizeof(double));
		BBt = (double*)malloc(r*r*sizeof(double));
		Q1t = (double*)malloc(r*m*sizeof(double));
		At  = (double*)malloc(n*m*sizeof(double));
		Qy  = (double*)malloc(m*r*sizeof(double));
		C   = (double*)malloc(r*r*sizeof(double));
		O2  = (double*)malloc(n*r*sizeof(double));
		dtranspose(B1,B1t,r,n1);
		dmatmul(BBt,B1,B1t,r,r,n1);
		free(B1t);
		dtranspose(Q1,Q1t,m,r);
		dtranspose(Ai,At,m,n);
		for (ii = 0; ii < q && info == 0; ++ii) {
			info = dtsqr(Qy,R,Y,m,r);
			// Old data: Q1*(B1*B1^T)*(Q1^T*Qy)
			dmatmulp(C,Q1t,Qy,r,r,m);
			dmatmul(Br,BBt,C,r,r,r);
			dmatmul(Y,Q1,Br,m,r,r);
			// New block: Ai*(Ai^T*Qy)
			dmatmulp(O2,At,Qy,n,r,m);
			dmatmul(aux,Ai,O2,m,r,n);
			for (int jj = 0; jj < m*r; ++jj) Y[jj] += aux[jj];
		}
		free(BBt); free(Q1t); free(At); free(Qy); free(C); free(O2);
	}
	free(Br); free(aux);

	// New base
	if (info == 0) info = dtsqr(Q2,R,Y,m,r);
	free(R); free(Y);
	if (!(info==0)) return info;

	// Transpose Q2t
	double *Q2t;
	Q2t = (double*)malloc(r*m*sizeof(double));
	dtranspose(Q2,Q2t,m,r);

	//Compute B modifier Q2.T*Q1
	double *Q2Q1;
	Q2Q1 = (double*)malloc(r*r*sizeof(double));
	dmatmulp(Q2Q1,Q2t,Q1,r,r,m);

	// Modify current B
	double *B2o;
	B2o = (double*)malloc(r*n1*sizeof(double));
	dmatmul(B2o,Q2Q1,B1,r,n1,r);
	free(Q2Q1);

	// Compute new chunk of B = Q2.T x A
	double *B2n;
	B2n = (double*)malloc(r*n*sizeof(double));
	dmatmulp(B2n,Q2t,Ai,r,n,m);
	free(Q2t);

	// Concatenate B2o and B2n
	for (int i = 0; i < r; ++i) {
		memcpy(B2+i*n2, B2o+i*n1, n1*sizeof(double));
		memcpy(B2+i*n2+n1, B2n+i*n, n*sizeof(double));
	}
	free(B2n); free(B2o);

	return info;
}

// Complex versions: the transposes of the real algorithm become conjugate transposes
// and the random sketch is real
int cqr_streaming(scomplex_t *Qi, scomplex_t *B, scomplex_t *Y, scomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)

		Y(m,r) must be preallocated
	*/
	int info = 0;
	int ii   = 0;
	// Multiply per a random matrix
	scomplex_t *omega;
	omega = (scomplex_t*)malloc(n*r*sizeof(scomplex_t));
	crandom_matrix(omega,n,r,seed);
	cmatmul(Y,Ai,omega,m,r,n);
	free(omega);

	// Transpose A
	scomplex_t *At;
	At = (scomplex_t*)malloc(n*m*sizeof(scomplex_t));
	cdagger(Ai,At,m,n);

	// Do power iterations
	scomplex_t *R, *Q2;
	R  = (scomplex_t*)malloc(r*r*sizeof(scomplex_t));
	Q2 = (scomplex_t*)malloc(n*r*sizeof(scomplex_t));
	for(ii=0;ii<q;++ii){
		info = ctsqr(Qi,R,Y,m,r);
		if (!(info==0)) {free(At); free(Q2); free(R); return info;}
		cmatmulp(Q2,At,Qi,n,r,m);
		cmatmul(Y,Ai,Q2,m,r,n);
	}
	free(At); free(Q2);

	// Call TSQR routine with the results from the power iterations
	info = ctsqr(Qi,R,Y,m,r);
	free(R);
	if (!(info==0)) return info;

	// Transpose Q
	scomplex_t *Qt;
	Qt = (scomplex_t*)malloc(r*m*sizeof(scomplex_t));
	cdagger(Qi,Qt,m,r);

	// Compute B = Q.T x A
	cmatmulp(B,Qt,Ai,r,n,m);
	free(Qt);

	return info;
}

int clocal_qr_streaming(scomplex_t *Qi, scomplex_t *B, scomplex_t *Y, scomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)

		Y(m,r) must be preallocated
	*/
	int info = 0;
	int ii   = 0;
	// Multiply per a random matrix
	scomplex_t *omega;
	omega = (scomplex_t*)malloc(n*r*sizeof(scomplex_t));
	crandom_matrix(omega,n,r,seed);
	cmatmul(Y,Ai,omega,m,r,n);
	free(omega);

	// Transpose A
	scomplex_t *At;
	At = (scomplex_t*)malloc(n*m*sizeof(scomplex_t));
	cdagger(Ai,At,m,n);

	// Do power iterations
	scomplex_t *R, *Q2;
	R  = (scomplex_t*)malloc(r*r*sizeof(scomplex_t));
	Q2 = (scomplex_t*)malloc(n*r*sizeof(scomplex_t));
	for(ii=0;ii<q;++ii){
		info = cqr(Qi,R,Y,m,r);
		if (!(info==0)) {free(At); free(Q2); free(R); return info;}
		cmatmul(Q2,At,Qi,n,r,m);
		cmatmul(Y,Ai,Q2,m,r,n);
	}
	free(At); free(Q2);

	// Call QR routine with the results from the power iterations
	info = cqr(Qi,R,Y,m,r);
	free(R);
	if (!(info==0)) return info;

	// Transpose Q
	scomplex_t *Qt;
	Qt = (scomplex_t*)malloc(r*m*sizeof(scomplex_t));
	cdagger(Qi,Qt,m,r);

	// Compute B = Q.T x A
	cmatmul(B,Qt,Ai,r,n,m);
	free(Qt);

	return info;
}

int crandomized_qr(scomplex_t *Qi, scomplex_t *B, scomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)
	*/
	int info = 0;
	scomplex_t *Y;
	Y = (scomplex_t*)malloc(m*r*sizeof(scomplex_t));

	// Call qr_streaming routine
	info = cqr_streaming(Qi,B,Y,Ai,m,n,r,q,seed);
	free(Y);

	return info;
}

int clocal_randomized_qr(scomplex_t *Qi, scomplex_t *B, scomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)
	*/
	int info = 0;
	scomplex_t *Y;
	Y = (scomplex_t*)malloc(m*r*sizeof(scomplex_t));

	// Call qr_streaming routine
	info = clocal_qr_streaming(Qi,B,Y,Ai,m,n,r,q,seed);
	free(Y);

	return info;
}

int cinit_randomized_qr(scomplex_t *Qi, scomplex_t *B, scomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		First block of a streaming randomized QR factorization: a randomized QR of the block, from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)
	*/
	return crandomized_qr(Qi,B,Ai,m,n,r,q,seed);
}

int cupdate_randomized_qr(scomplex_t *Q2, scomplex_t *B2, scomplex_t *Q1, scomplex_t *B1, scomplex_t *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed) {
	/*
		Update a streaming randomized QR factorization with a new block of columns, based on
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		The old data is only known through its projection Q1*B1, so the power iterations
		use A = [Q1*B1 | Ai], which stands for all the data so far:
			Y <- A*A^T*Y = Q1*(B1*B1^T)*(Q1^T*Y) + Ai*(Ai^T*Y)
		Iterating with Ai alone would converge to the modes of the new block, not of all the data.

		Ai(m,n)   new block of the data matrix dispersed on each processor.
		Q1(m,r)   current base dispersed on each processor.
		B1(r,n1)  current projection of the old data (the same on every processor).
		Q2(m,r)   new base.
		B2(r,n2)  projection of all the data, n2 = n1 + n.
	*/
	int info = 0;
	int ii   = 0;
	// Sketch Y = A*Omega = Q1*(B1*Omega_1) + Ai*Omega_2, with Omega(n2,r) split by rows
	scomplex_t *omega, *Br, *Y, *aux;
	omega = (scomplex_t*)malloc(n2*r*sizeof(scomplex_t));
	Br    = (scomplex_t*)malloc(r*r*sizeof(scomplex_t));
	Y     = (scomplex_t*)malloc(m*r*sizeof(scomplex_t));
	aux   = (scomplex_t*)malloc(m*r*sizeof(scomplex_t));
	crandom_matrix(omega,n2,r,seed);
	cmatmul(Br,B1,omega,r,r,n1);
	cmatmul(Y,Q1,Br,m,r,r);
	cmatmul(aux,Ai,omega+n1*r,m,r,n);
	for (ii = 0; ii < m*r; ++ii) Y[ii] += aux[ii];
	free(omega);

	// Power iterations on A*A^T
	scomplex_t *R;
	R = (scomplex_t*)malloc(r*r*sizeof(scomplex_t));
	if (q > 0) {
		scomplex_t *B1t, *BBt, *Q1t, *At, *Qy, *C, *O2;
		B1t = (scomplex_t*)malloc(n1*r*sizeof(scomplex_t));
		BBt = (scomplex_t*)malloc(r*r*sizeof(scomplex_t));
		Q1t = (scomplex_t*)malloc(r*m*sizeof(scomplex_t));
		At  = (scomplex_t*)malloc(n*m*sizeof(scomplex_t));
		Qy  = (scomplex_t*)malloc(m*r*sizeof(scomplex_t));
		C   = (scomplex_t*)malloc(r*r*sizeof(scomplex_t));
		O2  = (scomplex_t*)malloc(n*r*sizeof(scomplex_t));
		cdagger(B1,B1t,r,n1);
		cmatmul(BBt,B1,B1t,r,r,n1);
		free(B1t);
		cdagger(Q1,Q1t,m,r);
		cdagger(Ai,At,m,n);
		for (ii = 0; ii < q && info == 0; ++ii) {
			info = ctsqr(Qy,R,Y,m,r);
			// Old data: Q1*(B1*B1^T)*(Q1^T*Qy)
			cmatmulp(C,Q1t,Qy,r,r,m);
			cmatmul(Br,BBt,C,r,r,r);
			cmatmul(Y,Q1,Br,m,r,r);
			// New block: Ai*(Ai^T*Qy)
			cmatmulp(O2,At,Qy,n,r,m);
			cmatmul(aux,Ai,O2,m,r,n);
			for (int jj = 0; jj < m*r; ++jj) Y[jj] += aux[jj];
		}
		free(BBt); free(Q1t); free(At); free(Qy); free(C); free(O2);
	}
	free(Br); free(aux);

	// New base
	if (info == 0) info = ctsqr(Q2,R,Y,m,r);
	free(R); free(Y);
	if (!(info==0)) return info;

	// Transpose Q2t
	scomplex_t *Q2t;
	Q2t = (scomplex_t*)malloc(r*m*sizeof(scomplex_t));
	cdagger(Q2,Q2t,m,r);

	//Compute B modifier Q2.T*Q1
	scomplex_t *Q2Q1;
	Q2Q1 = (scomplex_t*)malloc(r*r*sizeof(scomplex_t));
	cmatmulp(Q2Q1,Q2t,Q1,r,r,m);

	// Modify current B
	scomplex_t *B2o;
	B2o = (scomplex_t*)malloc(r*n1*sizeof(scomplex_t));
	cmatmul(B2o,Q2Q1,B1,r,n1,r);
	free(Q2Q1);

	// Compute new chunk of B = Q2.T x A
	scomplex_t *B2n;
	B2n = (scomplex_t*)malloc(r*n*sizeof(scomplex_t));
	cmatmulp(B2n,Q2t,Ai,r,n,m);
	free(Q2t);

	// Concatenate B2o and B2n
	for (int i = 0; i < r; ++i) {
		memcpy(B2+i*n2, B2o+i*n1, n1*sizeof(scomplex_t));
		memcpy(B2+i*n2+n1, B2n+i*n, n*sizeof(scomplex_t));
	}
	free(B2n); free(B2o);

	return info;
}

int zqr_streaming(dcomplex_t *Qi, dcomplex_t *B, dcomplex_t *Y, dcomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)

		Y(m,r) must be preallocated
	*/
	int info = 0;
	int ii   = 0;
	// Multiply per a random matrix
	dcomplex_t *omega;
	omega = (dcomplex_t*)malloc(n*r*sizeof(dcomplex_t));
	zrandom_matrix(omega,n,r,seed);
	zmatmul(Y,Ai,omega,m,r,n);
	free(omega);

	// Transpose A
	dcomplex_t *At;
	At = (dcomplex_t*)malloc(n*m*sizeof(dcomplex_t));
	zdagger(Ai,At,m,n);

	// Do power iterations
	dcomplex_t *R, *Q2;
	R  = (dcomplex_t*)malloc(r*r*sizeof(dcomplex_t));
	Q2 = (dcomplex_t*)malloc(n*r*sizeof(dcomplex_t));
	for(ii=0;ii<q;++ii){
		info = ztsqr(Qi,R,Y,m,r);
		if (!(info==0)) {free(At); free(Q2); free(R); return info;}
		zmatmulp(Q2,At,Qi,n,r,m);
		zmatmul(Y,Ai,Q2,m,r,n);
	}
	free(At); free(Q2);

	// Call TSQR routine with the results from the power iterations
	info = ztsqr(Qi,R,Y,m,r);
	free(R);
	if (!(info==0)) return info;

	// Transpose Q
	dcomplex_t *Qt;
	Qt = (dcomplex_t*)malloc(r*m*sizeof(dcomplex_t));
	zdagger(Qi,Qt,m,r);

	// Compute B = Q.T x A
	zmatmulp(B,Qt,Ai,r,n,m);
	free(Qt);

	return info;
}

int zlocal_qr_streaming(dcomplex_t *Qi, dcomplex_t *B, dcomplex_t *Y, dcomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)

		Y(m,r) must be preallocated
	*/
	int info = 0;
	int ii   = 0;
	// Multiply per a random matrix
	dcomplex_t *omega;
	omega = (dcomplex_t*)malloc(n*r*sizeof(dcomplex_t));
	zrandom_matrix(omega,n,r,seed);
	zmatmul(Y,Ai,omega,m,r,n);
	free(omega);

	// Transpose A
	dcomplex_t *At;
	At = (dcomplex_t*)malloc(n*m*sizeof(dcomplex_t));
	zdagger(Ai,At,m,n);

	// Do power iterations
	dcomplex_t *R, *Q2;
	R  = (dcomplex_t*)malloc(r*r*sizeof(dcomplex_t));
	Q2 = (dcomplex_t*)malloc(n*r*sizeof(dcomplex_t));
	for(ii=0;ii<q;++ii){
		info = zqr(Qi,R,Y,m,r);
		if (!(info==0)) {free(At); free(Q2); free(R); return info;}
		zmatmul(Q2,At,Qi,n,r,m);
		zmatmul(Y,Ai,Q2,m,r,n);
	}
	free(At); free(Q2);

	// Call QR routine with the results from the power iterations
	info = zqr(Qi,R,Y,m,r);
	free(R);
	if (!(info==0)) return info;

	// Transpose Q
	dcomplex_t *Qt;
	Qt = (dcomplex_t*)malloc(r*m*sizeof(dcomplex_t));
	zdagger(Qi,Qt,m,r);

	// Compute B = Q.T x A
	zmatmul(B,Qt,Ai,r,n,m);
	free(Qt);

	return info;
}

int zrandomized_qr(dcomplex_t *Qi, dcomplex_t *B, dcomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)
	*/
	int info = 0;
	dcomplex_t *Y;
	Y = (dcomplex_t*)malloc(m*r*sizeof(dcomplex_t));

	// Call qr_streaming routine
	info = zqr_streaming(Qi,B,Y,Ai,m,n,r,q,seed);
	free(Y);

	return info;
}

int zlocal_randomized_qr(dcomplex_t *Qi, dcomplex_t *B, dcomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		Randomized QR factorization with oversampling and power iterations with the algorithm from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)
	*/
	int info = 0;
	dcomplex_t *Y;
	Y = (dcomplex_t*)malloc(m*r*sizeof(dcomplex_t));

	// Call qr_streaming routine
	info = zlocal_qr_streaming(Qi,B,Y,Ai,m,n,r,q,seed);
	free(Y);

	return info;
}

int zinit_randomized_qr(dcomplex_t *Qi, dcomplex_t *B, dcomplex_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed) {
	/*
		First block of a streaming randomized QR factorization: a randomized QR of the block, from
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		Ai(m,n)  data matrix dispersed on each processor.
		Qi(m,r)
		B (r,n)
	*/
	return zrandomized_qr(Qi,B,Ai,m,n,r,q,seed);
}

int zupdate_randomized_qr(dcomplex_t *Q2, dcomplex_t *B2, dcomplex_t *Q1, dcomplex_t *B1, dcomplex_t *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed) {
	/*
		Update a streaming randomized QR factorization with a new block of columns, based on
		Erichson, N. B., Voronin, S., Brunton, S. L., & Kutz, J. N. (2016).
		Randomized matrix decompositions using R. arXiv preprint arXiv:1608.02148.

		The old data is only known through its projection Q1*B1, so the power iterations
		use A = [Q1*B1 | Ai], which stands for all the data so far:
			Y <- A*A^T*Y = Q1*(B1*B1^T)*(Q1^T*Y) + Ai*(Ai^T*Y)
		Iterating with Ai alone would converge to the modes of the new block, not of all the data.

		Ai(m,n)   new block of the data matrix dispersed on each processor.
		Q1(m,r)   current base dispersed on each processor.
		B1(r,n1)  current projection of the old data (the same on every processor).
		Q2(m,r)   new base.
		B2(r,n2)  projection of all the data, n2 = n1 + n.
	*/
	int info = 0;
	int ii   = 0;
	// Sketch Y = A*Omega = Q1*(B1*Omega_1) + Ai*Omega_2, with Omega(n2,r) split by rows
	dcomplex_t *omega, *Br, *Y, *aux;
	omega = (dcomplex_t*)malloc(n2*r*sizeof(dcomplex_t));
	Br    = (dcomplex_t*)malloc(r*r*sizeof(dcomplex_t));
	Y     = (dcomplex_t*)malloc(m*r*sizeof(dcomplex_t));
	aux   = (dcomplex_t*)malloc(m*r*sizeof(dcomplex_t));
	zrandom_matrix(omega,n2,r,seed);
	zmatmul(Br,B1,omega,r,r,n1);
	zmatmul(Y,Q1,Br,m,r,r);
	zmatmul(aux,Ai,omega+n1*r,m,r,n);
	for (ii = 0; ii < m*r; ++ii) Y[ii] += aux[ii];
	free(omega);

	// Power iterations on A*A^T
	dcomplex_t *R;
	R = (dcomplex_t*)malloc(r*r*sizeof(dcomplex_t));
	if (q > 0) {
		dcomplex_t *B1t, *BBt, *Q1t, *At, *Qy, *C, *O2;
		B1t = (dcomplex_t*)malloc(n1*r*sizeof(dcomplex_t));
		BBt = (dcomplex_t*)malloc(r*r*sizeof(dcomplex_t));
		Q1t = (dcomplex_t*)malloc(r*m*sizeof(dcomplex_t));
		At  = (dcomplex_t*)malloc(n*m*sizeof(dcomplex_t));
		Qy  = (dcomplex_t*)malloc(m*r*sizeof(dcomplex_t));
		C   = (dcomplex_t*)malloc(r*r*sizeof(dcomplex_t));
		O2  = (dcomplex_t*)malloc(n*r*sizeof(dcomplex_t));
		zdagger(B1,B1t,r,n1);
		zmatmul(BBt,B1,B1t,r,r,n1);
		free(B1t);
		zdagger(Q1,Q1t,m,r);
		zdagger(Ai,At,m,n);
		for (ii = 0; ii < q && info == 0; ++ii) {
			info = ztsqr(Qy,R,Y,m,r);
			// Old data: Q1*(B1*B1^T)*(Q1^T*Qy)
			zmatmulp(C,Q1t,Qy,r,r,m);
			zmatmul(Br,BBt,C,r,r,r);
			zmatmul(Y,Q1,Br,m,r,r);
			// New block: Ai*(Ai^T*Qy)
			zmatmulp(O2,At,Qy,n,r,m);
			zmatmul(aux,Ai,O2,m,r,n);
			for (int jj = 0; jj < m*r; ++jj) Y[jj] += aux[jj];
		}
		free(BBt); free(Q1t); free(At); free(Qy); free(C); free(O2);
	}
	free(Br); free(aux);

	// New base
	if (info == 0) info = ztsqr(Q2,R,Y,m,r);
	free(R); free(Y);
	if (!(info==0)) return info;

	// Transpose Q2t
	dcomplex_t *Q2t;
	Q2t = (dcomplex_t*)malloc(r*m*sizeof(dcomplex_t));
	zdagger(Q2,Q2t,m,r);

	//Compute B modifier Q2.T*Q1
	dcomplex_t *Q2Q1;
	Q2Q1 = (dcomplex_t*)malloc(r*r*sizeof(dcomplex_t));
	zmatmulp(Q2Q1,Q2t,Q1,r,r,m);

	// Modify current B
	dcomplex_t *B2o;
	B2o = (dcomplex_t*)malloc(r*n1*sizeof(dcomplex_t));
	zmatmul(B2o,Q2Q1,B1,r,n1,r);
	free(Q2Q1);

	// Compute new chunk of B = Q2.T x A
	dcomplex_t *B2n;
	B2n = (dcomplex_t*)malloc(r*n*sizeof(dcomplex_t));
	zmatmulp(B2n,Q2t,Ai,r,n,m);
	free(Q2t);

	// Concatenate B2o and B2n
	for (int i = 0; i < r; ++i) {
		memcpy(B2+i*n2, B2o+i*n1, n1*sizeof(dcomplex_t));
		memcpy(B2+i*n2+n1, B2n+i*n, n*sizeof(dcomplex_t));
	}
	free(B2n); free(B2o);

	return info;
}
