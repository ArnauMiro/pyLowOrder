#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Python interface for DMD.
#
# Last rev: 14/12/2026
from __future__ import print_function, division

cimport cython
cimport numpy as np

import numpy as np

#from libc.complex  cimport creal, cimag
cdef extern from "<complex.h>" nogil:
	float  complex I
	# Decomposing complex values
	float cimagf(float complex z)
	float crealf(float complex z)
	double cimag(double complex z)
	double creal(double complex z)
cdef double complex J = 1j
from libc.stdlib     cimport malloc, free
from libc.string     cimport memcpy, memset
from libc.math       cimport sqrt, log, atan2
from ..vmmath.cfuncs cimport real, real_complex
from ..vmmath.cfuncs cimport c_stranspose, c_smatmul, c_smatmulp, c_svecmat, c_stemporal_mean, c_ssubtract_mean, c_stsqr_svd, c_srandomized_svd, c_ssvd, c_scompute_truncation_residual, c_scompute_truncation
from ..vmmath.cfuncs cimport c_dtranspose, c_dmatmul, c_dmatmulp, c_dvecmat, c_dtemporal_mean, c_dsubtract_mean, c_dtsqr_svd, c_drandomized_svd, c_dsvd, c_dcompute_truncation_residual, c_dcompute_truncation
from ..vmmath.cfuncs cimport c_cmatmult, c_cvecmat, c_cinverse, c_ccholesky, c_ceigen, c_cvandermonde, c_cvandermonde_time, c_csort
from ..vmmath.cfuncs cimport c_zmatmult, c_zvecmat, c_zinverse, c_zcholesky, c_zeigen, c_zvandermonde, c_zvandermonde_time, c_zsort

from ..utils.cr       import cr, cr_block
from ..utils.errors   import raiseError
from ..utils.mpi      import mpi_bcast
from ..utils.checks   import check_svd_method

# SVD methods of run (see utils.check_svd_method), as integer codes for the workers
cdef enum:
	METHOD_TSQR_SVD   = 0
	METHOD_SVD        = 1
	METHOD_RANDOMIZED = 2

cdef int _method_code(str method):
	if method == 'svd':        return METHOD_SVD
	if method == 'randomized': return METHOD_RANDOMIZED
	return METHOD_TSQR_SVD



## DMD run method
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _srun(float[:,::1] X, float r, int remove_mean, int method, int qpow, int seed, float[:] W):
	'''
	Run DMD analysis of a matrix X.

	Inputs:
		- X[ndims*nmesh,n_temp_snapshots]: data matrix
		- remove_mean:                     whether or not to remove the mean flow
		- r:                               maximum truncation residual

	Returns:
		- Phi:      DMD Modes
		- muReal:   Real part of the eigenvalues
		- muImag:   Imaginary part of the eigenvalues
		- b:        Amplitude of the DMD modes
		- Variables needed to reconstruct flow
	'''
	# Variables
	cdef int m = X.shape[0], n = X.shape[1], retval
	cdef float *X_mean
	cdef float *Y
	cdef int iaux, icol, irow
	cdef bint weighted = W is not None
	cdef float *W_sqrt = NULL
	cdef np.complex64_t *W_inv
	# Output arrays:
	# Allocate memory
	Y  = <float*>malloc(m*n*sizeof(float))

	# Remove mean if required
	if remove_mean:
		with cr_block('DMD.temporal_mean'):
			X_mean = <float*>malloc(m*sizeof(float))
			# Compute temporal mean
			c_stemporal_mean(X_mean,&X[0,0],m,n)
			# Compute and subtract the temporal mean
			c_ssubtract_mean(Y,&X[0,0],X_mean,m,n)
			free(X_mean)
	else:
		memcpy(Y,&X[0,0],m*n*sizeof(float))

	# Energy norm: scale the data by the square root of the diagonal of W
	if weighted:
		W_sqrt = <float*>malloc(m*sizeof(float))
		for iaux in range(m):
			W_sqrt[iaux] = <float>sqrt(<double>W[iaux])
		c_svecmat(W_sqrt,Y,m,n)

	# Get the first N-1 snapshots: Y1 = Y[:,:-1]
	cdef float *Y1
	cdef float *Y2
	with cr_block('DMD.split_snapshots'):
		Y1 = <float*>malloc(m*(n-1)*sizeof(float))
		Y2 = <float*>malloc(m*(n-1)*sizeof(float))
		for irow in range(m):
			for icol in range(n-1):
				Y1[irow*(n-1) + icol] = Y[irow*n + icol]
				Y2[irow*(n-1) + icol] = Y[irow*n + icol + 1]
		free(Y)

	# Compute SVD: randomized, with r the number of modes as in POD, or TSQR or LAPACK SVD and truncation
	# The SVD of Y1 (m,n-1) gives mn modes: n-1 with 'tsqr_svd' (also on a rank with no rows), min(m,n-1) with 'svd'
	cdef int nr, mn = min(m,n-1) if method == METHOD_SVD else n-1
	cdef float *U
	cdef float *S
	cdef float *V
	cdef float *Ur
	cdef float *Sr
	cdef float *Vr
	if method == METHOD_RANDOMIZED:
		with cr_block('DMD.SVD'):
			nr = int(r)
			Ur = <float*>malloc(m*nr*sizeof(float))
			Sr = <float*>malloc(nr*sizeof(float))
			Vr = <float*>malloc(nr*(n-1)*sizeof(float))
			retval = c_srandomized_svd(Ur, Sr, Vr, Y1, m, n-1, nr, qpow, seed)
		if not retval == 0: raiseError('Problems computing SVD!')
		free(Y1)
	else:
		with cr_block('DMD.SVD'):
			U  = <float*>malloc(m*mn*sizeof(float))
			S  = <float*>malloc(mn*sizeof(float))
			V  = <float*>malloc(mn*(n-1)*sizeof(float))
			if method == METHOD_SVD:
				retval = c_ssvd(U, S, V, Y1, m, n-1) # overwrites Y1, freed below
			else:
				retval = c_stsqr_svd(U, S, V, Y1, m, n-1)
		if not retval == 0: raiseError('Problems computing SVD!')
		free(Y1)
		# Truncate
		with cr_block('DMD.truncate'):
			nr = int(r) if r >= 1 else c_scompute_truncation_residual(S,r,mn)
			if nr > mn: nr = mn # at most all the modes, as in Python
			Ur = <float*>malloc(m*nr*sizeof(float))
			Sr = <float*>malloc(nr*sizeof(float))
			Vr = <float*>malloc(nr*(n-1)*sizeof(float))
			c_scompute_truncation(Ur,Sr,Vr,U,S,V,m,n-1,mn,nr)
			free(U)
			free(V)
			free(S)

	# Project Jacobian of the snapshots into the POD basis
	cdef float *aux1
	cdef float *aux2
	cdef float *aux3
	cdef float *Atilde
	cdef float *Urt
	with cr_block('DMD.linear_mapping'):
		aux1   = <float*>malloc(nr*(n-1)*sizeof(float))
		aux2   = <float*>malloc(nr*(n-1)*sizeof(float))
		aux3   = <float*>malloc(nr*sizeof(float))
		Atilde = <float*>malloc(nr*nr*sizeof(float))
		Urt    = <float*>malloc(nr*m*sizeof(float))
		c_stranspose(Ur, Urt, m, nr)
		c_smatmulp(aux1, Urt, Y2, nr, n-1, m)
		for icol in range(n-1):
			for irow in range(nr):
				aux2[icol*nr + irow] = Vr[irow*(n-1) + icol]/Sr[irow]
		c_smatmul(Atilde, aux1, aux2, nr, nr, n-1)
		free(aux1)
		free(aux3)
		free(Urt)

	# Compute eigenmodes
	cdef float *auxmuReal
	cdef float *auxmuImag
	cdef np.complex64_t *w
	auxmuReal = <float*>malloc(nr*sizeof(float))
	auxmuImag = <float*>malloc(nr*sizeof(float))
	w         = <np.complex64_t*>malloc(nr*nr*sizeof(np.complex64_t))
	with cr_block('DMD.eigendecomposition'):
		retval = c_ceigen(auxmuReal,auxmuImag,w,Atilde,nr,nr)
	if not retval == 0: raiseError('Problems computing the eigendecomposition!')
	free(Atilde)

	# Computation of DMD modes
	cdef np.complex64_t *auxPhi
	cdef np.complex64_t *aux1C
	cdef np.complex64_t *aux2C
	cdef float a
	cdef float b
	cdef float c
	cdef float d
	cdef float div
	with cr_block('DMD.modes'):
		auxPhi = <np.complex64_t*>malloc(m*nr*sizeof(np.complex64_t))
		aux1C  = <np.complex64_t*>malloc(nr*sizeof(np.complex64_t))
		aux2C  = <np.complex64_t*>malloc(nr*sizeof(np.complex64_t))
		for iaux in range(m):
			for icol in range(nr):
				aux1C[icol] = 0 + 0*I
				for irow in range(n-1):
					aux1C[icol] += Y2[iaux*(n-1) + irow]*aux2[irow*nr + icol]
			c_cmatmult(aux2C, aux1C, w, 1, nr, nr, 'N', 'N')
			memcpy(&auxPhi[iaux*nr], aux2C, nr*sizeof(np.complex64_t))
		free(aux2)
		free(Y2)
		for icol in range(nr):
			c = auxmuReal[icol]
			d = auxmuImag[icol]
			div = c*c + d*d
			for iaux in range(m):
				a = crealf(auxPhi[iaux*nr + icol])
				b = cimagf(auxPhi[iaux*nr + icol])
				auxPhi[iaux*nr + icol] = (a*c + b*d)/div + (b*c - a*d)/div*I
		# Recover the physical modes from the transformed ones
		if weighted:
			W_inv = <np.complex64_t*>malloc(m*sizeof(np.complex64_t))
			for iaux in range(m):
				W_inv[iaux] = 1.0/W_sqrt[iaux] + 0*I
			c_cvecmat(W_inv,auxPhi,m,nr)
			free(W_inv)
			free(W_sqrt)

	# Amplitudes according to: Jovanovic et. al. 2014 DOI: 10.1063
	cdef np.complex64_t *auxbJov
	cdef np.complex64_t *aux3C
	cdef np.complex64_t *aux4C
	cdef np.complex64_t *Vand
	cdef np.complex64_t *P
	cdef np.complex64_t *Pinv
	cdef np.complex64_t *q

	auxbJov = <np.complex64_t*>malloc(nr*sizeof(np.complex64_t))
	aux3C   = <np.complex64_t*>malloc(nr*nr*sizeof(np.complex64_t))
	aux4C   = <np.complex64_t*>malloc(nr*nr*sizeof(np.complex64_t))
	Vand    = <np.complex64_t*>malloc((nr*(n-1))*sizeof(np.complex64_t))
	P       = <np.complex64_t*>malloc(nr*nr*sizeof(np.complex64_t))
	Pinv    = <np.complex64_t*>malloc(nr*nr*sizeof(np.complex64_t))
	q       = <np.complex64_t*>malloc(nr*sizeof(np.complex64_t))

	cdef int ii
	cdef int jj
	with cr_block('DMD.amplitudes'):
		c_cvandermonde(Vand, auxmuReal, auxmuImag, nr, n-1)
		c_cmatmult(aux3C, w, w, nr, nr, nr, 'C', 'N')
		c_cmatmult(aux4C, Vand, Vand, nr, nr, n-1, 'N', 'C')

		for irow in range(nr):
			for icol in range(nr): # Loop on the columns of the Vandermonde matrix
				P[irow*nr + icol]  = crealf(aux3C[irow*nr + icol])*crealf(aux4C[irow*nr + icol])
				P[irow*nr + icol] += -crealf(aux3C[irow*nr + icol])*cimagf(aux4C[irow*nr + icol])*I 
				P[irow*nr + icol] += cimagf(aux3C[irow*nr + icol])*crealf(aux4C[irow*nr + icol])*I
				P[irow*nr + icol] += cimagf(aux3C[irow*nr + icol])*cimagf(aux4C[irow*nr + icol])
		retval = c_ccholesky(P, nr)
		if not retval == 0: raiseError('Problems computing Cholesky factorization!')

		for iaux in range(nr):
			for irow in range(nr):
				aux1C[irow] = 0 + 0*I
				for icol in range(n-1):# casting Vr to a complex, at the same time, it is multiplied by S and Vand
					aux1C[irow] += Sr[irow]*Vr[irow*(n-1) + icol]*(crealf(Vand[iaux*(n-1) + icol])+cimagf(Vand[iaux*(n-1) + icol])*I)
				aux2C[irow] = w[irow*nr + iaux]
			c_cmatmult(&q[iaux], aux1C, aux2C, 1, 1, nr, 'N', 'N')

		memcpy(Pinv, P, nr*nr*sizeof(np.complex64_t))
		for ii in range(nr):
			q[ii] = crealf(q[ii]) - cimagf(q[ii])*I
			for jj in range(nr - ii):
				P[ii*nr + ii+jj]   = crealf(P[(ii+jj)*nr + ii])  - cimagf(P[(ii+jj)*nr + ii])*I
				P[(ii+jj)*nr + ii] = crealf(Pinv[ii*nr + ii+jj]) - cimagf(Pinv[ii*nr + ii+jj])*I

		retval = c_cinverse(Pinv, nr, 'L')
		if not retval == 0: raiseError('Problems computing the Inverse!')

		c_cmatmult(aux1C, Pinv, q, nr, 1, nr, 'N', 'N')

		retval = c_cinverse(P, nr, 'U')
		if not retval == 0: raiseError('Problems computing the Inverse!')

		c_cmatmult(auxbJov, P, aux1C, nr, 1, nr, 'N', 'N')

	# Free allocated arrays before reordering
	free(Ur)
	free(Sr)
	free(Vr)
	free(aux1C)
	free(aux2C)
	free(aux3C)
	free(aux4C)
	free(w)
	free(Vand)
	free(q)
	free(P)
	free(Pinv)

	# Order modes and eigenvalues according to its amplitude
	cdef int *auxOrd
	auxOrd = <int*>malloc(nr*sizeof(int))
	cdef np.ndarray[np.float32_t,ndim=1] muReal   = np.zeros((nr),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=1] muImag   = np.zeros((nr),dtype=np.float32)
	cdef np.ndarray[np.complex64_t,ndim=2] Phi  = np.zeros((m,nr),order='C',dtype=np.complex64)
	cdef np.ndarray[np.complex64_t,ndim=1] bJov = np.zeros((nr,),dtype=np.complex64)

	with cr_block('DMD.qsort'):
		c_csort(auxbJov, auxOrd, nr)
	with cr_block('DMD.sort'):
		for ii in range(nr):
			muReal[nr-(auxOrd[ii]+1)] = auxmuReal[ii]
			muImag[nr-(auxOrd[ii]+1)] = auxmuImag[ii]
			bJov[nr-(auxOrd[ii]+1)]   = auxbJov[ii]
			for jj in range(m):
				Phi[jj,nr-(auxOrd[ii]+1)]  = auxPhi[jj*nr + ii]

	# Free the variables that had to be ordered
	free(auxmuReal)
	free(auxmuImag)
	free(auxbJov)
	free(auxPhi)
	free(auxOrd)

	# Ensure that all conjugate modes are in the same order
	cdef bint p = 0
	cdef float iimag
	with cr_block('DMD.conjugate'):
		for ii in range(nr):
			if p == 1:
				p = 0
				continue
			iimag = muImag[ii]
			if iimag < 0:
				muImag[ii]   =  muImag[ii+1]
				muImag[ii+1] = -muImag[ii]
				bJov[ii]     = crealf(bJov[ii])   + cimagf(bJov[ii+1])*I
				bJov[ii+1]   = crealf(bJov[ii+1]) - cimagf(bJov[ii])*I
				for jj in range(m):
					Phi[jj,ii]   = crealf(Phi[jj,ii])   + cimagf(Phi[jj,ii+1])*I
					Phi[jj,ii+1] = crealf(Phi[jj,ii+1]) - cimagf(Phi[jj,ii+1])*I
				p = 1
				continue
			if iimag > 0:
				p = 1
				continue
	
	# Return
	return muReal, muImag, Phi, bJov

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _drun(double[:,::1] X, double r, int remove_mean, int method, int qpow, int seed, double[:] W):
	'''
	Run DMD analysis of a matrix X.

	Inputs:
		- X[ndims*nmesh,n_temp_snapshots]: data matrix
		- remove_mean:                     whether or not to remove the mean flow
		- r:                               maximum truncation residual

	Returns:
		- Phi:      DMD Modes
		- muReal:   Real part of the eigenvalues
		- muImag:   Imaginary part of the eigenvalues
		- b:        Amplitude of the DMD modes
		- Variables needed to reconstruct flow
	'''
	# Variables
	cdef int m = X.shape[0], n = X.shape[1], retval
	cdef double *X_mean
	cdef double *Y
	cdef int iaux, icol, irow
	cdef bint weighted = W is not None
	cdef double *W_sqrt = NULL
	cdef np.complex128_t *W_inv
	# Output arrays:
	# Allocate memory
	Y  = <double*>malloc(m*n*sizeof(double))

	# Remove mean if required
	if remove_mean:
		with cr_block('DMD.temporal_mean'):
			X_mean = <double*>malloc(m*sizeof(double))
			# Compute temporal mean
			c_dtemporal_mean(X_mean,&X[0,0],m,n)
			# Compute and subtract the temporal mean
			c_dsubtract_mean(Y,&X[0,0],X_mean,m,n)
			free(X_mean)
	else:
		memcpy(Y,&X[0,0],m*n*sizeof(double))

	# Energy norm: scale the data by the square root of the diagonal of W
	if weighted:
		W_sqrt = <double*>malloc(m*sizeof(double))
		for iaux in range(m):
			W_sqrt[iaux] = <double>sqrt(<double>W[iaux])
		c_dvecmat(W_sqrt,Y,m,n)

	#Get the first N-1 snapshots: Y1 = Y[:,:-1]
	cdef double *Y1
	cdef double *Y2
	with cr_block('DMD.split_snapshots'):
		Y1 = <double*>malloc(m*(n-1)*sizeof(double))
		Y2 = <double*>malloc(m*(n-1)*sizeof(double))
		for irow in range(m):
			for icol in range(n-1):
				Y1[irow*(n-1) + icol] = Y[irow*n + icol]
				Y2[irow*(n-1) + icol] = Y[irow*n + icol + 1]
		free(Y)

	# Compute SVD: randomized, with r the number of modes as in POD, or TSQR or LAPACK SVD and truncation
	# The SVD of Y1 (m,n-1) gives mn modes: n-1 with 'tsqr_svd' (also on a rank with no rows), min(m,n-1) with 'svd'
	cdef int nr, mn = min(m,n-1) if method == METHOD_SVD else n-1
	cdef double *U
	cdef double *S
	cdef double *V
	cdef double *Ur
	cdef double *Sr
	cdef double *Vr
	if method == METHOD_RANDOMIZED:
		with cr_block('DMD.SVD'):
			nr = int(r)
			Ur = <double*>malloc(m*nr*sizeof(double))
			Sr = <double*>malloc(nr*sizeof(double))
			Vr = <double*>malloc(nr*(n-1)*sizeof(double))
			retval = c_drandomized_svd(Ur, Sr, Vr, Y1, m, n-1, nr, qpow, seed)
		if not retval == 0: raiseError('Problems computing SVD!')
		free(Y1)
	else:
		with cr_block('DMD.SVD'):
			U  = <double*>malloc(m*mn*sizeof(double))
			S  = <double*>malloc(mn*sizeof(double))
			V  = <double*>malloc(mn*(n-1)*sizeof(double))
			if method == METHOD_SVD:
				retval = c_dsvd(U, S, V, Y1, m, n-1) # overwrites Y1, freed below
			else:
				retval = c_dtsqr_svd(U, S, V, Y1, m, n-1)
		if not retval == 0: raiseError('Problems computing SVD!')
		free(Y1)
		# Truncate
		with cr_block('DMD.truncate'):
			nr = int(r) if r >= 1 else c_dcompute_truncation_residual(S,r,mn)
			if nr > mn: nr = mn # at most all the modes, as in Python
			Ur = <double*>malloc(m*nr*sizeof(double))
			Sr = <double*>malloc(nr*sizeof(double))
			Vr = <double*>malloc(nr*(n-1)*sizeof(double))
			c_dcompute_truncation(Ur,Sr,Vr,U,S,V,m,n-1,mn,nr)
			free(U)
			free(V)
			free(S)

	# Project Jacobian of the snapshots into the POD basis
	cdef double *aux1
	cdef double *aux2
	cdef double *aux3
	cdef double *Atilde
	cdef double *Urt
	with cr_block('DMD.linear_mapping'):
		aux1   = <double*>malloc(nr*(n-1)*sizeof(double))
		aux2   = <double*>malloc(nr*(n-1)*sizeof(double))
		aux3   = <double*>malloc(nr*sizeof(double))
		Atilde = <double*>malloc(nr*nr*sizeof(double))
		Urt    = <double*>malloc(nr*m*sizeof(double))
		c_dtranspose(Ur, Urt, m, nr)
		c_dmatmulp(aux1, Urt, Y2, nr, n-1, m)
		for icol in range(n-1):
			for irow in range(nr):
				aux2[icol*nr + irow] = Vr[irow*(n-1) + icol]/Sr[irow]
		c_dmatmul(Atilde, aux1, aux2, nr, nr, n-1)
		free(aux1)
		free(aux3)
		free(Urt)

	# Compute eigenmodes
	cdef double *auxmuReal
	cdef double *auxmuImag
	cdef np.complex128_t *w
	auxmuReal = <double*>malloc(nr*sizeof(double))
	auxmuImag = <double*>malloc(nr*sizeof(double))
	w         = <np.complex128_t*>malloc(nr*nr*sizeof(np.complex128_t))
	with cr_block('DMD.eigendecomposition'):
		retval = c_zeigen(auxmuReal,auxmuImag,w,Atilde,nr,nr)
	if not retval == 0: raiseError('Problems computing the eigendecomposition!')
	free(Atilde)

	# Computation of DMD modes
	cdef np.complex128_t *auxPhi
	cdef np.complex128_t *aux1C
	cdef np.complex128_t *aux2C
	cdef double a
	cdef double b
	cdef double c
	cdef double d
	cdef double div
	with cr_block('DMD.modes'):
		auxPhi = <np.complex128_t*>malloc(m*nr*sizeof(np.complex128_t))
		aux1C  = <np.complex128_t*>malloc(nr*sizeof(np.complex128_t))
		aux2C  = <np.complex128_t*>malloc(nr*sizeof(np.complex128_t))
		for iaux in range(m):
			for icol in range(nr):
				aux1C[icol] = 0 + 0*J
				for irow in range(n-1):
					aux1C[icol] += Y2[iaux*(n-1) + irow]*aux2[irow*nr + icol]
			c_zmatmult(aux2C, aux1C, w, 1, nr, nr, 'N', 'N')
			memcpy(&auxPhi[iaux*nr], aux2C, nr*sizeof(np.complex128_t))
		free(aux2)
		free(Y2)
		for icol in range(nr):
			c = auxmuReal[icol]
			d = auxmuImag[icol]
			div = c*c + d*d
			for iaux in range(m):
				a = creal(auxPhi[iaux*nr + icol])
				b = cimag(auxPhi[iaux*nr + icol])
				auxPhi[iaux*nr + icol] = (a*c + b*d)/div + (b*c - a*d)/div*J
		# Recover the physical modes from the transformed ones
		if weighted:
			W_inv = <np.complex128_t*>malloc(m*sizeof(np.complex128_t))
			for iaux in range(m):
				W_inv[iaux] = 1.0/W_sqrt[iaux] + 0*J
			c_zvecmat(W_inv,auxPhi,m,nr)
			free(W_inv)
			free(W_sqrt)

	# Amplitudes according to: Jovanovic et. al. 2014 DOI: 10.1063
	cdef np.complex128_t *auxbJov
	cdef np.complex128_t *aux3C
	cdef np.complex128_t *aux4C
	cdef np.complex128_t *Vand
	cdef np.complex128_t *P
	cdef np.complex128_t *Pinv
	cdef np.complex128_t *q

	auxbJov = <np.complex128_t*>malloc(nr*sizeof(np.complex128_t))
	aux3C   = <np.complex128_t*>malloc(nr*nr*sizeof(np.complex128_t))
	aux4C   = <np.complex128_t*>malloc(nr*nr*sizeof(np.complex128_t))
	Vand    = <np.complex128_t*>malloc((nr*(n-1))*sizeof(np.complex128_t))
	P       = <np.complex128_t*>malloc(nr*nr*sizeof(np.complex128_t))
	Pinv    = <np.complex128_t*>malloc(nr*nr*sizeof(np.complex128_t))
	q       = <np.complex128_t*>malloc(nr*sizeof(np.complex128_t))

	cdef int ii
	cdef int jj
	with cr_block('DMD.amplitudes'):
		c_zvandermonde(Vand, auxmuReal, auxmuImag, nr, n-1)
		c_zmatmult(aux3C, w, w, nr, nr, nr, 'C', 'N')
		c_zmatmult(aux4C, Vand, Vand, nr, nr, n-1, 'N', 'C')

		for irow in range(nr):
			for icol in range(nr): #Loop on the columns of the Vandermonde matrix
				P[irow*nr + icol]  = creal(aux3C[irow*nr + icol])*creal(aux4C[irow*nr + icol])
				P[irow*nr + icol] += -creal(aux3C[irow*nr + icol])*cimag(aux4C[irow*nr + icol])*J
				P[irow*nr + icol] += cimag(aux3C[irow*nr + icol])*creal(aux4C[irow*nr + icol])*J
				P[irow*nr + icol] += cimag(aux3C[irow*nr + icol])*cimag(aux4C[irow*nr + icol])
		retval = c_zcholesky(P, nr)
		if not retval == 0: raiseError('Problems computing Cholesky factorization!')

		for iaux in range(nr):
			for irow in range(nr):
				aux1C[irow] = 0 + 0*J
				for icol in range(n-1):#casting Vr to a complex, at the same time, it is multiplied by S and Vand
					aux1C[irow] += Sr[irow]*Vr[irow*(n-1) + icol]*(creal(Vand[iaux*(n-1) + icol])+cimag(Vand[iaux*(n-1) + icol])*J)
				aux2C[irow] = w[irow*nr + iaux]
			c_zmatmult(&q[iaux], aux1C, aux2C, 1, 1, nr, 'N', 'N')

		memcpy(Pinv, P, nr*nr*sizeof(np.complex128_t))
		for ii in range(nr):
			q[ii] = creal(q[ii]) - cimag(q[ii])*J
			for jj in range(nr - ii):
				P[ii*nr + ii+jj]   = creal(P[(ii+jj)*nr + ii])  - cimag(P[(ii+jj)*nr + ii])*J
				P[(ii+jj)*nr + ii] = creal(Pinv[ii*nr + ii+jj]) - cimag(Pinv[ii*nr + ii+jj])*J

		retval = c_zinverse(Pinv, nr, 'L')
		if not retval == 0: raiseError('Problems computing the Inverse!')

		c_zmatmult(aux1C, Pinv, q, nr, 1, nr, 'N', 'N')

		retval = c_zinverse(P, nr, 'U')
		if not retval == 0: raiseError('Problems computing the Inverse!')

		c_zmatmult(auxbJov, P, aux1C, nr, 1, nr, 'N', 'N')

	# Free allocated arrays before reordering
	free(Ur)
	free(Sr)
	free(Vr)
	free(aux1C)
	free(aux2C)
	free(aux3C)
	free(aux4C)
	free(w)
	free(Vand)
	free(q)
	free(P)
	free(Pinv)

	# Order modes and eigenvalues according to its amplitude
	cdef int *auxOrd
	auxOrd = <int*>malloc(nr*sizeof(int))
	cdef np.ndarray[np.double_t,ndim=1] muReal   = np.zeros((nr),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=1] muImag   = np.zeros((nr),dtype=np.double)
	cdef np.ndarray[np.complex128_t,ndim=2] Phi  = np.zeros((m,nr),order='C',dtype=np.complex128)
	cdef np.ndarray[np.complex128_t,ndim=1] bJov = np.zeros((nr,),dtype=np.complex128)

	with cr_block('DMD.qsort'):
		c_zsort(auxbJov, auxOrd, nr)
	with cr_block('DMD.sort'):
		for ii in range(nr):
			muReal[nr-(auxOrd[ii]+1)] = auxmuReal[ii]
			muImag[nr-(auxOrd[ii]+1)] = auxmuImag[ii]
			bJov[nr-(auxOrd[ii]+1)]   = auxbJov[ii]
			for jj in range(m):
				Phi[jj,nr-(auxOrd[ii]+1)]  = auxPhi[jj*nr + ii]

	# Free the variables that had to be ordered
	free(auxmuReal)
	free(auxmuImag)
	free(auxbJov)
	free(auxPhi)
	free(auxOrd)

	# Ensure that all conjugate modes are in the same order
	cdef bint p = 0
	cdef double iimag
	with cr_block('DMD.conjugate'):
		for ii in range(nr):
			if p == 1:
				p = 0
				continue
			iimag = muImag[ii]
			if iimag < 0:
				muImag[ii]   =  muImag[ii+1]
				muImag[ii+1] = -muImag[ii]
				bJov[ii]     = creal(bJov[ii])   + cimag(bJov[ii+1])*J
				bJov[ii+1]   = creal(bJov[ii+1]) - cimag(bJov[ii])*J
				for jj in range(m):
					Phi[jj,ii]   = creal(Phi[jj,ii])   + cimag(Phi[jj,ii+1])*J
					Phi[jj,ii+1] = creal(Phi[jj,ii+1]) - cimag(Phi[jj,ii+1])*J
				p = 1
				continue
			if iimag > 0:
				p = 1
				continue
	
	# Return
	return muReal, muImag, Phi, bJov

@cr('DMD.run')
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def run(real[:,::1] X, real r, int remove_mean=False, str method='tsqr_svd', int q=3, int seed=-1, real[:] W=None):
	r'''
	Dynamic mode decomposition of a snapshot matrix.

	The rows of X (points times components) are distributed over the MPI ranks;
	the snapshots are the columns, equispaced in time. The amplitudes follow
	Jovanovic, M. R., Schmid, P. J. and Nichols, J. W. (2014), Sparsity-promoting
	dynamic mode decomposition, Phys. Fluids, 26, 024103, doi: 10.1063/1.4863670.
	The modes are sorted by decreasing amplitude, with the positive frequency of
	each conjugate pair first.

	Args:
		X (np.ndarray): Local rows of the snapshot matrix (M,N).
		r (float): Truncation of the POD basis: the number of modes if r >= 1, the target residual if 0 < r < 1, and the fraction abs(r) of the cumulative sum of the singular values to retain if -1 <= r < 0. With method='randomized' it is the number of modes.
		remove_mean (bool, optional): Subtract the temporal mean before the decomposition. Kept by default: the mean is then the mode of zero frequency, while removing it reduces DMD to a temporal discrete Fourier transform (Chen, K. K., Tu, J. H. and Rowley, C. W. (2012), Variants of dynamic mode decomposition: boundary condition, Koopman, and Fourier analyses, J. Nonlinear Sci., 22, 887-915, doi: 10.1007/s00332-012-9130-9) (default: ``False``).
		method (str, optional): SVD algorithm of the POD basis of the first N-1 snapshots, as in POD.run: ``'tsqr_svd'`` (at least N-1 rows on each rank with rows), ``'svd'`` (serial only, any shape, e.g. a wide latent space) or ``'randomized'`` (at least r rows on each rank with rows). Not the same option as the method of runMulti (default: ``'tsqr_svd'``).
		q (int, optional): Number of power iterations of the randomized SVD (default: ``3``).
		seed (int, optional): Seed of the random sketch; -1 picks a random seed. Only used with method='randomized' (default: ``-1``).
		W (np.ndarray, optional): Local rows of the diagonal of the inner product weight matrix (M,); no weighting when None (default: ``None``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Real part of the eigenvalues muReal (K,), imaginary part muImag (K,), local rows of the modes Phi (M,K) and amplitudes bJov (K,).
	'''
	# The SVD is on the first N-1 snapshots
	check_svd_method(method,X.shape[0],X.shape[1]-1,int(r),caller='DMD.run')
	cdef int imethod = _method_code(method)
	# seed=-1 picks a random seed. Each rank holds some rows of A and the sketch is Y = A*Omega,
	# so every rank must draw the same Omega: rank 0 picks the seed and broadcasts it.
	# Seeds stay below 2**30 to leave room for the block offset of update_qr_streaming.
	seed = mpi_bcast(np.random.default_rng().integers(2**30)) if seed < 0 else seed
	if real is double:
		return _drun(X,r,remove_mean,imethod,q,seed,W)
	else:
		return _srun(X,r,remove_mean,imethod,q,seed,W)


## DMD frequency damping
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _sfrequency_damping(float[:] rreal, float[:] iimag, float dt):
	'''
	Computation of the damping ratio and the frequency of each mode
	'''
	cdef int ii, n = rreal.shape[0]
	cdef float mod
	cdef float arg

	cdef np.ndarray[np.float32_t,ndim=1] delta = np.zeros((n),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=1] omega = np.zeros((n),dtype=np.float32)

	for ii in range(n):
		mod       = sqrt(rreal[ii]*rreal[ii] + iimag[ii]*iimag[ii])
		delta[ii] = log(mod)/dt
		arg       = atan2(iimag[ii], rreal[ii])
		omega[ii] = arg/dt
	return delta, omega

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dfrequency_damping(double[:] rreal, double[:] iimag, double dt):
	'''
	Computation of the damping ratio and the frequency of each mode
	'''
	cdef int ii, n = rreal.shape[0]
	cdef double mod
	cdef double arg

	cdef np.ndarray[np.double_t,ndim=1] delta = np.zeros((n),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=1] omega = np.zeros((n),dtype=np.double)

	for ii in range(n):
		mod       = sqrt(rreal[ii]*rreal[ii] + iimag[ii]*iimag[ii])
		delta[ii] = log(mod)/dt
		arg       = atan2(iimag[ii], rreal[ii])
		omega[ii] = arg/dt
	return delta, omega

@cr('DMD.frequency_damping')
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def frequency_damping(real[:] muReal, real[:] muImag, real dt):
	r'''
	Growth rate and angular frequency of the DMD modes.

	Args:
		muReal (np.ndarray): Real part of the eigenvalues (K,).
		muImag (np.ndarray): Imaginary part of the eigenvalues (K,).
		dt (float): Time step between snapshots.

	Returns:
		tuple[np.ndarray, np.ndarray]: Growth rate delta = log(abs(mu))/dt and angular frequency omega = arg(mu)/dt.
	'''
	if real is double:
		return _dfrequency_damping(muReal,muImag,dt)
	else:
		return _sfrequency_damping(muReal,muImag,dt)


## Flow reconstruction
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _sreconstruction_jovanovic(np.complex64_t[:,::1] Phi, float[::1] muReal, float[::1] muImag, float[::1] t, np.complex64_t[::1] bJov):
	'''
	Computation of the reconstructed flow from the DMD computations
	'''
	cdef int i, j, m  = Phi.shape[0], n  = t.shape[0], nr = Phi.shape[1]
	cdef np.complex64_t *Vand
	cdef np.ndarray[np.complex64_t,ndim=2] Zdmd = np.zeros((m,n),order='C',dtype=np.complex64)
	cdef np.ndarray[np.float32_t,ndim=2] Zreal = np.empty((m,n),order='C',dtype=np.float32)

	Vand = <np.complex64_t*>malloc(nr*n*sizeof(np.complex64_t))

	c_cvandermonde_time(Vand, &muReal[0], &muImag[0], nr, n, &t[0])
	c_cvecmat(&bJov[0], Vand, nr, n)
	c_cmatmult(&Zdmd[0,0], &Phi[0,0], Vand, m, n, nr, 'N', 'N')
	
	free(Vand)

	# Copy the real part into a C contiguous array (a .real view is strided)
	for i in range(m):
		for j in range(n):
			Zreal[i,j] = Zdmd[i,j].real

	return Zreal

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dreconstruction_jovanovic(np.complex128_t[:,::1] Phi, double[::1] muReal, double[::1] muImag, double[::1] t, np.complex128_t[::1] bJov):
	'''
	Computation of the reconstructed flow from the DMD computations
	'''
	cdef int i, j, m  = Phi.shape[0], n  = t.shape[0], nr = Phi.shape[1]
	cdef np.complex128_t *Vand
	cdef np.ndarray[np.complex128_t,ndim=2] Zdmd = np.zeros((m,n),order='C',dtype=np.complex128)
	cdef np.ndarray[np.double_t,ndim=2] Zreal = np.empty((m,n),order='C',dtype=np.double)

	Vand = <np.complex128_t*>malloc(nr*n*sizeof(np.complex128_t))

	c_zvandermonde_time(Vand, &muReal[0], &muImag[0], nr, n, &t[0])
	c_zvecmat(&bJov[0], Vand, nr, n)
	c_zmatmult(&Zdmd[0,0], &Phi[0,0], Vand, m, n, nr, 'N', 'N')
	
	free(Vand)

	# Copy the real part into a C contiguous array (a .real view is strided)
	for i in range(m):
		for j in range(n):
			Zreal[i,j] = Zdmd[i,j].real

	return Zreal

@cr('DMD.reconstruction_jovanovic')
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def reconstruction_jovanovic(real_complex[:,::1] Phi, real[::1] muReal, real[::1] muImag, real[::1] t, real_complex[::1] bJov):
	r'''
	Reconstruct the snapshots from the DMD modes, eigenvalues and amplitudes.

	The eigenvalues are raised to the power t, so t counts time steps from the
	first snapshot passed to run: t = (time - time[0])/dt, not the physical time.

	Args:
		Phi (np.ndarray): Local rows of the modes (M,K).
		muReal (np.ndarray): Real part of the eigenvalues (K,).
		muImag (np.ndarray): Imaginary part of the eigenvalues (K,).
		t (np.ndarray): Instants to reconstruct, in time steps (Nt,).
		bJov (np.ndarray): Amplitudes (K,).

	Returns:
		np.ndarray: Real part of the reconstructed snapshots (M,Nt).
	'''
	if real_complex is np.complex128_t:
		return _dreconstruction_jovanovic(Phi,muReal,muImag,t,bJov)
	else:
		return _sreconstruction_jovanovic(Phi,muReal,muImag,t,bJov)
