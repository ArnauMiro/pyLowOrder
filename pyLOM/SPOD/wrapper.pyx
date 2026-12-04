#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Python interface for SPOD.
#
# Last rev: 02/09/2022
from __future__ import print_function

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
	# Conjugating complex values
	float  complex conjf(float complex z)
	double complex conj(double complex z)
cdef double complex J = 1j
from libc.stdlib     cimport malloc, free
from libc.string     cimport memcpy, memset
from libc.math       cimport pow, floor, ceil, log2, sqrt
from ..vmmath.cfuncs cimport real, real_complex
from ..vmmath.cfuncs cimport c_ssort, c_svector_mean, c_stemporal_mean, c_ssubtract_mean, c_shammwin, c_sfft1D, c_cifft1D, c_ctsqr_svd, c_cvecmat
from ..vmmath.cfuncs cimport c_dsort, c_dvector_mean, c_dtemporal_mean, c_dsubtract_mean, c_dhammwin, c_dfft1D, c_zifft1D, c_ztsqr_svd, c_zvecmat

from ..utils.cr       import cr, cr_start, cr_stop
from ..utils.errors   import raiseError


@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _sfft(np.complex64_t *out, float *Xf, float winWeight, int nDFT, int nf):
	cdef int i
	cdef float fact = winWeight/nDFT
	cdef np.complex64_t *Yf
	# Allocate memory
	Yf = <np.complex64_t*>malloc(nDFT*sizeof(np.complex64_t))
	# Compute FFT
	c_sfft1D(Yf,Xf,nDFT)
	# Multiply by a factor
	for i in range(nf):
		out[i] = fact*Yf[i]
	# Free memory
	free(Yf)

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _dfft(np.complex128_t *out, double *Xf, double winWeight, int nDFT, int nf):
	cdef int i
	cdef double fact = winWeight/nDFT
	cdef np.complex128_t *Yf
	# Allocate memory
	Yf = <np.complex128_t*>malloc(nDFT*sizeof(np.complex128_t))
	# Compute FFT
	c_dfft1D(Yf,Xf,nDFT)
	# Multiply by a factor
	for i in range(nf):
		out[i] = fact*Yf[i]
	# Free memory
	free(Yf)

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _ssort(float *L, float *P, np.complex64_t *A, float *f, int M, int nBlks, int nf):
	cdef int ii, jj, r, i, j, k, icyc, ncyc
	cdef float *v
	cdef int *sigma
	cdef int *start
	cdef float *tmpl
	cdef float tmp, tmp2
	cdef np.complex64_t tmpac, tmp2ac
	v     = <float*>malloc(nf*sizeof(float))
	sigma = <int*>malloc(nf*sizeof(int))
	start = <int*>malloc(nf*sizeof(int))
	tmpl  = <float*>malloc(nBlks*sizeof(float))
	# Copy to v
	for ii in range(nf):
		v[ii] = L[nBlks*ii + 0]
	# Obtain index array that sorts v
	c_ssort(v,sigma,nf)
	free(v)
	# Build the destination permutation sigma: element ii goes to
	# position nf-sigma[ii]-1 (reversed order, i.e. descending)
	for ii in range(nf):
		sigma[ii] = nf-sigma[ii]-1
	# Decompose sigma into cycles, recording the starting element of each
	# cycle in start (elements already visited are marked negative).
	# Cycles of length one need no reordering and are skipped.
	ncyc = 0
	for i in range(nf):
		if sigma[i] < 0: continue # already in a previous cycle
		if sigma[i] == i: # cycle of length one: mark and skip
			sigma[i] = -i-1
			continue
		start[ncyc] = i
		ncyc = ncyc + 1
		j = i
		while True:
			k        = sigma[j]
			sigma[j] = -k-1 # mark as visited
			if k == i: break # cycle closed
			j = k
	# Restore sigma
	for ii in range(nf):
		sigma[ii] = -sigma[ii]-1
	# Reorder f and L in place: rotate each cycle using a single temporary
	# element (one row of nBlks elements for L), so that no copy of f, L
	# or P is needed. Element j of the cycle goes to position sigma[j].
	for icyc in range(ncyc):
		i   = start[icyc]
		j   = i
		tmp = f[i]
		memcpy(tmpl,&L[nBlks*i],nBlks*sizeof(float))
		while True:
			k = sigma[j]
			if k == i: break # cycle closed
			# Rotate f
			tmp2 = f[k]; f[k] = tmp; tmp = tmp2
			# Rotate L
			for jj in range(nBlks):
				tmp2          = L[nBlks*k+jj]
				L[nBlks*k+jj] = tmpl[jj]
				tmpl[jj]      = tmp2
			j = k
		f[i] = tmp
		memcpy(&L[nBlks*i],tmpl,nBlks*sizeof(float))
	# Reorder P in place: the same permutation acts on the columns of each
	# of the M*nBlks rows of P (contiguous arrays of nf elements), which
	# are rotated cycle by cycle using a single temporary element
	for r in range(M*nBlks):
		for icyc in range(ncyc):
			i   = start[icyc]
			j   = i
			tmp = P[nf*r+i]
			while True:
				k = sigma[j]
				if k == i: break # cycle closed
				tmp2      = P[nf*r+k]
				P[nf*r+k] = tmp
				tmp       = tmp2
				j         = k
			P[nf*r+i] = tmp
	# Reorder A in place: the same permutation acts on the (complex) columns
	# of each of the nBlks*nBlks rows of A (contiguous arrays of nf
	# elements), which are rotated cycle by cycle using a single temporary
	# element
	for r in range(nBlks*nBlks):
		for icyc in range(ncyc):
			i     = start[icyc]
			j     = i
			tmpac = A[nf*r+i]
			while True:
				k = sigma[j]
				if k == i: break # cycle closed
				tmp2ac    = A[nf*r+k]
				A[nf*r+k] = tmpac
				tmpac     = tmp2ac
				j         = k
			A[nf*r+i] = tmpac
	free(start)
	free(tmpl)
	free(sigma)

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _dsort(double *L, double *P, np.complex128_t *A, double *f, int M, int nBlks, int nf):
	cdef int ii, jj, r, i, j, k, icyc, ncyc
	cdef double *v
	cdef int *sigma
	cdef int *start
	cdef double *tmpl
	cdef double tmp, tmp2
	cdef np.complex128_t tmpac, tmp2ac
	v     = <double*>malloc(nf*sizeof(double))
	sigma = <int*>malloc(nf*sizeof(int))
	start = <int*>malloc(nf*sizeof(int))
	tmpl  = <double*>malloc(nBlks*sizeof(double))
	# Copy to v
	for ii in range(nf):
		v[ii] = L[nBlks*ii + 0]
	# Obtain index array that sorts v
	c_dsort(v,sigma,nf)
	free(v)
	# Build the destination permutation sigma: element ii goes to
	# position nf-sigma[ii]-1 (reversed order, i.e. descending)
	for ii in range(nf):
		sigma[ii] = nf-sigma[ii]-1
	# Decompose sigma into cycles, recording the starting element of each
	# cycle in start (elements already visited are marked negative).
	# Cycles of length one need no reordering and are skipped.
	ncyc = 0
	for i in range(nf):
		if sigma[i] < 0: continue # already in a previous cycle
		if sigma[i] == i: # cycle of length one: mark and skip
			sigma[i] = -i-1
			continue
		start[ncyc] = i
		ncyc = ncyc + 1
		j = i
		while True:
			k        = sigma[j]
			sigma[j] = -k-1 # mark as visited
			if k == i: break # cycle closed
			j = k
	# Restore sigma
	for ii in range(nf):
		sigma[ii] = -sigma[ii]-1
	# Reorder f and L in place: rotate each cycle using a single temporary
	# element (one row of nBlks elements for L), so that no copy of f, L
	# or P is needed. Element j of the cycle goes to position sigma[j].
	for icyc in range(ncyc):
		i   = start[icyc]
		j   = i
		tmp = f[i]
		memcpy(tmpl,&L[nBlks*i],nBlks*sizeof(double))
		while True:
			k = sigma[j]
			if k == i: break # cycle closed
			# Rotate f
			tmp2 = f[k]; f[k] = tmp; tmp = tmp2
			# Rotate L
			for jj in range(nBlks):
				tmp2          = L[nBlks*k+jj]
				L[nBlks*k+jj] = tmpl[jj]
				tmpl[jj]      = tmp2
			j = k
		f[i] = tmp
		memcpy(&L[nBlks*i],tmpl,nBlks*sizeof(double))
	# Reorder P in place: the same permutation acts on the columns of each
	# of the M*nBlks rows of P (contiguous arrays of nf elements), which
	# are rotated cycle by cycle using a single temporary element
	for r in range(M*nBlks):
		for icyc in range(ncyc):
			i   = start[icyc]
			j   = i
			tmp = P[nf*r+i]
			while True:
				k = sigma[j]
				if k == i: break # cycle closed
				tmp2      = P[nf*r+k]
				P[nf*r+k] = tmp
				tmp       = tmp2
				j         = k
			P[nf*r+i] = tmp
	# Reorder A in place: the same permutation acts on the (complex) columns
	# of each of the nBlks*nBlks rows of A (contiguous arrays of nf
	# elements), which are rotated cycle by cycle using a single temporary
	# element
	for r in range(nBlks*nBlks):
		for icyc in range(ncyc):
			i     = start[icyc]
			j     = i
			tmpac = A[nf*r+i]
			while True:
				k = sigma[j]
				if k == i: break # cycle closed
				tmp2ac    = A[nf*r+k]
				A[nf*r+k] = tmpac
				tmpac     = tmp2ac
				j         = k
			A[nf*r+i] = tmpac
	free(start)
	free(tmpl)
	free(sigma)

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _csort(float *L, np.complex64_t *P, np.complex64_t *A, float *f, int M, int nBlks, int nf):
	cdef int ii, jj, r, i, j, k, icyc, ncyc
	cdef float *v
	cdef int *sigma
	cdef int *start
	cdef float *tmpl
	cdef float tmp, tmp2
	cdef np.complex64_t tmpc, tmp2c
	v     = <float*>malloc(nf*sizeof(float))
	sigma = <int*>malloc(nf*sizeof(int))
	start = <int*>malloc(nf*sizeof(int))
	tmpl  = <float*>malloc(nBlks*sizeof(float))
	# Copy to v
	for ii in range(nf):
		v[ii] = L[nBlks*ii + 0]
	# Obtain index array that sorts v
	c_ssort(v,sigma,nf)
	free(v)
	# Build the destination permutation sigma: element ii goes to
	# position nf-sigma[ii]-1 (reversed order, i.e. descending)
	for ii in range(nf):
		sigma[ii] = nf-sigma[ii]-1
	# Decompose sigma into cycles, recording the starting element of each
	# cycle in start (elements already visited are marked negative).
	# Cycles of length one need no reordering and are skipped.
	ncyc = 0
	for i in range(nf):
		if sigma[i] < 0: continue # already in a previous cycle
		if sigma[i] == i: # cycle of length one: mark and skip
			sigma[i] = -i-1
			continue
		start[ncyc] = i
		ncyc = ncyc + 1
		j = i
		while True:
			k        = sigma[j]
			sigma[j] = -k-1 # mark as visited
			if k == i: break # cycle closed
			j = k
	# Restore sigma
	for ii in range(nf):
		sigma[ii] = -sigma[ii]-1
	# Reorder f and L in place: rotate each cycle using a single temporary
	# element (one row of nBlks elements for L), so that no copy of f, L
	# or P is needed. Element j of the cycle goes to position sigma[j].
	for icyc in range(ncyc):
		i   = start[icyc]
		j   = i
		tmp = f[i]
		memcpy(tmpl,&L[nBlks*i],nBlks*sizeof(float))
		while True:
			k = sigma[j]
			if k == i: break # cycle closed
			# Rotate f
			tmp2 = f[k]; f[k] = tmp; tmp = tmp2
			# Rotate L
			for jj in range(nBlks):
				tmp2          = L[nBlks*k+jj]
				L[nBlks*k+jj] = tmpl[jj]
				tmpl[jj]      = tmp2
			j = k
		f[i] = tmp
		memcpy(&L[nBlks*i],tmpl,nBlks*sizeof(float))
	# Reorder P in place: the same permutation acts on the (complex) columns
	# of each of the M*nBlks rows of P (contiguous arrays of nf elements),
	# which are rotated cycle by cycle using a single temporary element
	for r in range(M*nBlks):
		for icyc in range(ncyc):
			i   = start[icyc]
			j   = i
			tmpc = P[nf*r+i]
			while True:
				k = sigma[j]
				if k == i: break # cycle closed
				tmp2c      = P[nf*r+k]
				P[nf*r+k] = tmpc
				tmpc       = tmp2c
				j         = k
			P[nf*r+i] = tmpc
	# Reorder A in place: the same permutation acts on the (complex) columns
	# of each of the nBlks*nBlks rows of A (contiguous arrays of nf
	# elements), which are rotated cycle by cycle using a single temporary
	# element
	for r in range(nBlks*nBlks):
		for icyc in range(ncyc):
			i     = start[icyc]
			j     = i
			tmpc  = A[nf*r+i]
			while True:
				k = sigma[j]
				if k == i: break # cycle closed
				tmp2c     = A[nf*r+k]
				A[nf*r+k] = tmpc
				tmpc      = tmp2c
				j         = k
			A[nf*r+i] = tmpc
	free(start)
	free(tmpl)
	free(sigma)

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _zsort(double *L, np.complex128_t *P, np.complex128_t *A, double *f, int M, int nBlks, int nf):
	cdef int ii, jj, r, i, j, k, icyc, ncyc
	cdef double *v
	cdef int *sigma
	cdef int *start
	cdef double *tmpl
	cdef double tmp, tmp2
	cdef np.complex128_t tmpc, tmp2c
	v     = <double*>malloc(nf*sizeof(double))
	sigma = <int*>malloc(nf*sizeof(int))
	start = <int*>malloc(nf*sizeof(int))
	tmpl  = <double*>malloc(nBlks*sizeof(double))
	# Copy to v
	for ii in range(nf):
		v[ii] = L[nBlks*ii + 0]
	# Obtain index array that sorts v
	c_dsort(v,sigma,nf)
	free(v)
	# Build the destination permutation sigma: element ii goes to
	# position nf-sigma[ii]-1 (reversed order, i.e. descending)
	for ii in range(nf):
		sigma[ii] = nf-sigma[ii]-1
	# Decompose sigma into cycles, recording the starting element of each
	# cycle in start (elements already visited are marked negative).
	# Cycles of length one need no reordering and are skipped.
	ncyc = 0
	for i in range(nf):
		if sigma[i] < 0: continue # already in a previous cycle
		if sigma[i] == i: # cycle of length one: mark and skip
			sigma[i] = -i-1
			continue
		start[ncyc] = i
		ncyc = ncyc + 1
		j = i
		while True:
			k        = sigma[j]
			sigma[j] = -k-1 # mark as visited
			if k == i: break # cycle closed
			j = k
	# Restore sigma
	for ii in range(nf):
		sigma[ii] = -sigma[ii]-1
	# Reorder f and L in place: rotate each cycle using a single temporary
	# element (one row of nBlks elements for L), so that no copy of f, L
	# or P is needed. Element j of the cycle goes to position sigma[j].
	for icyc in range(ncyc):
		i   = start[icyc]
		j   = i
		tmp = f[i]
		memcpy(tmpl,&L[nBlks*i],nBlks*sizeof(double))
		while True:
			k = sigma[j]
			if k == i: break # cycle closed
			# Rotate f
			tmp2 = f[k]; f[k] = tmp; tmp = tmp2
			# Rotate L
			for jj in range(nBlks):
				tmp2          = L[nBlks*k+jj]
				L[nBlks*k+jj] = tmpl[jj]
				tmpl[jj]      = tmp2
			j = k
		f[i] = tmp
		memcpy(&L[nBlks*i],tmpl,nBlks*sizeof(double))
	# Reorder P in place: the same permutation acts on the (complex) columns
	# of each of the M*nBlks rows of P (contiguous arrays of nf elements),
	# which are rotated cycle by cycle using a single temporary element
	for r in range(M*nBlks):
		for icyc in range(ncyc):
			i   = start[icyc]
			j   = i
			tmpc = P[nf*r+i]
			while True:
				k = sigma[j]
				if k == i: break # cycle closed
				tmp2c      = P[nf*r+k]
				P[nf*r+k] = tmpc
				tmpc       = tmp2c
				j         = k
			P[nf*r+i] = tmpc
	# Reorder A in place: the same permutation acts on the (complex) columns
	# of each of the nBlks*nBlks rows of A (contiguous arrays of nf
	# elements), which are rotated cycle by cycle using a single temporary
	# element
	for r in range(nBlks*nBlks):
		for icyc in range(ncyc):
			i     = start[icyc]
			j     = i
			tmpc  = A[nf*r+i]
			while True:
				k = sigma[j]
				if k == i: break # cycle closed
				tmp2c     = A[nf*r+k]
				A[nf*r+k] = tmpc
				tmpc      = tmp2c
				j         = k
			A[nf*r+i] = tmpc
	free(start)
	free(tmpl)
	free(sigma)


## SPOD run method
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _srun(float[:,:] X, float[:] t, int nDFT, int nolap, int remove_mean, float[:] W, bint complex_out):
	'''
	Run SPOD analysis of a matrix X.

	Inputs:
		- X[ndims*nmesh,nt]: data matrix
		- dt:                timestep between adjacent snapshots
		- npwin:             number of points in each window (0 will set default value: ~10% nt)
		- nolap:             number of overlap points between windows (0 will set default value: 50% nwin)
		- remove_mean:       whether or not to remove the mean flow
		- W[ndims*nmesh]:    diagonal of the inner-product weight matrix (energy norm); None for no weighting
		- complex_out:       whether to keep the complex modes or store only their real part

	Returns:
		- L:  modal energy spectra.
		- P:  SPOD modes (complex if complex_out, real otherwise), whose spatial dimensions are identical to those of X.
		- f:  frequency vector.
		- A:  block-wise SPOD expansion coefficients, complex, of shape (nBlks*nBlks,nf); row r*nBlks+b pairs mode rank r+1
		      with block b+1 at each frequency (columns sorted by decreasing modal energy, as in P).
	''' 
	cdef int i, iblk, ifreq, ip, i0, r, nBlks, nf, M = X.shape[0], N = X.shape[1]
	cdef float winWeight, sqnBlks, dt = t[1] - t[0]

	cdef float *window
	cdef float *X_mean
	cdef float *Xf
	cdef float *Y
	cdef float *S
	cdef np.complex64_t *qk
	cdef np.complex64_t *Q
	cdef np.complex64_t *U
	cdef np.complex64_t *V
	cdef np.complex64_t *qf
	cdef np.complex64_t *cS
	cdef bint weighted
	cdef float *W_sqrt

	# Output arrays
	cdef np.ndarray[np.float32_t,ndim=2] L
	cdef np.ndarray[np.float32_t,ndim=2] P
	cdef np.ndarray[np.complex64_t,ndim=2] Pc
	cdef np.ndarray[np.float32_t,ndim=1] f
	cdef np.ndarray[np.complex64_t,ndim=2] A

	# Deal with the window gain
	if nDFT == 0: 
		nDFT = <int>(pow(2,floor(log2(N/10))))
	# Allocate vector
	window = <float*>malloc(nDFT*sizeof(float))
	# Compute Hamming window
	c_shammwin(window,nDFT)

	# Correction for FFT window gain
	winWeight = 1.0/c_svector_mean(window,0,nDFT)

	if nolap == 0:
		nolap = <int>(floor(nDFT/2))

	nBlks = <int>(floor((N-nolap)/(nDFT-nolap)))

	# At least one block must fit in the record
	if nBlks < 1:
		raiseError('SPOD.run: number of blocks (%d) is lower than 1! At least nDFT (%d) snapshots are needed to fit one window, but the record has %d. Reduce nDFT/nolap.'%(nBlks,nDFT,N))

	# The block SVD (TSQR) requires nBlks <= M (spatial points)
	if nBlks > M:
		raiseError('SPOD.run: number of blocks (%d) exceeds the number of spatial points (%d)! Reduce nDFT/nolap to obtain fewer blocks.' % (nBlks,M))

	# Remove temporal mean
	Y = <float*>malloc(M*N*sizeof(float))
	if remove_mean:
		cr_start('SPOD.temporal_mean',0)
		X_mean = <float*>malloc(M*sizeof(float))
		# Compute temporal mean
		c_stemporal_mean(X_mean,&X[0,0],M,N)
		# Compute substract temporal mean
		c_ssubtract_mean(Y,&X[0,0],X_mean,M,N)
		free(X_mean)
		cr_stop('SPOD.temporal_mean',0)
	else:
		memcpy(Y,&X[0,0],M*N*sizeof(float))

	# Inner-product weight (energy norm): diagonal of the weight matrix W.
	# The data is scaled by the square root of the diagonal of W so that the
	# plain SVD below yields the modal energies in the W inner product.
	# Providing a valid weight vector is the user's responsibility.
	weighted = W is not None
	W_sqrt = NULL
	if weighted:
		# Square root of the diagonal of W
		W_sqrt = <float*>malloc(M*sizeof(float))
		for i in range(M):
			W_sqrt[i] = sqrt(W[i])
		# Scale the data rows
		for i in range(M):
			for j in range(N):
				Y[N*i + j] = Y[N*i + j]*W_sqrt[i]

	# Set frequency axis
	nf = <int>(ceil(nDFT/2)) + 1

	f = np.zeros((nf,)       ,dtype=np.float32)
	L = np.zeros((nf,nBlks)  ,dtype=np.float32)
	A = np.zeros((nBlks*nBlks,nf),dtype=np.complex64)
	if complex_out:
		Pc = np.zeros((M*nBlks,nf),dtype=np.complex64)
	else:
		P  = np.zeros((M*nBlks,nf),dtype=np.float32)

	# Set frequency axis
	for i in range(nf):
		f[i] = <float>(i)/dt/<float>(nDFT)

	# Allocate memory
	Xf = <float*>malloc(nDFT*sizeof(float))
	qk = <np.complex64_t*>malloc(M*nf*sizeof(np.complex64_t))
	Q  = <np.complex64_t*>malloc(M*nf*nBlks*sizeof(np.complex64_t))
	cr_start('SPOD.fft',0)
	for iblk in range(nBlks):
		i0 = iblk*(nDFT - nolap)
		for ip in range(M):
			# Populate Xf
			for i in range(nDFT):
				Xf[i] = Y[N*ip + (i + i0)] * window[i]
			# FFT on Xf
			_sfft(&qk[nf*ip],Xf,winWeight,nDFT,nf)
			# Multiply qk
			for i in range(1,nf-1):
				qk[nf*ip + i] *= <float>(2.0)
		# Populate Q
		for ip in range(M):
			for i in range(nf):
				Q[nf*nBlks*ip + nBlks*i + iblk] = qk[nf*ip + i]
	cr_stop('SPOD.fft',0)

	free(qk)
	free(window)
	free(Xf)

	# Allocate memory
	qf = <np.complex64_t*>malloc(M*nBlks*sizeof(np.complex64_t))
	U  = <np.complex64_t*>malloc(M*nBlks*sizeof(np.complex64_t))
	S  = <float*>malloc(nBlks*sizeof(float))
	V  = <np.complex64_t*>malloc(nBlks*nBlks*sizeof(np.complex64_t))
	cS = <np.complex64_t*>malloc(nBlks*sizeof(np.complex64_t))
	sqnBlks = <float>sqrt(<double>nBlks)

	cr_start('SPOD.SVD',0)
	for ifreq in range(nf):
		# Load block in qf
		for i in range(M):
			for iblk in range(nBlks):
				qf[nBlks*i + iblk] = Q[nf*nBlks*i + nBlks*ifreq + iblk]/sqrt(nBlks)
		# Run SVD
		c_ctsqr_svd(U,S,V,qf,M,nBlks)
		# Store P, keeping the complex modes or only their real part depending on complex_out
		if complex_out:
			for i in range(M):
				for iblk in range(nBlks):
					Pc[i + M*iblk,ifreq] = U[nBlks*i + iblk]
		else:
			for i in range(M):
				for iblk in range(nBlks):
					P[i + M*iblk,ifreq] = crealf(U[nBlks*i + iblk])
		# Store L
		for iblk in range(nBlks):
			L[ifreq,iblk] = S[iblk]*S[iblk]
		# Store the block-wise expansion coefficients A = sqrt(nBlks)*diag(S)*VT,
		# so that the Fourier realizations verify Q = P*A (per frequency).
		# The rows of V are scaled by sqrt(nBlks)*S (vecmat) and the
		# result is stored as the column ifreq of A
		for r in range(nBlks):
			cS[r] = sqnBlks*S[r]
		c_cvecmat(cS,V,nBlks,nBlks)
		for i in range(nBlks*nBlks):
			A[i,ifreq] = V[i]
	cr_stop('SPOD.SVD',0)

	free(qf)
	free(Q)
	free(U)
	free(S)
	free(V)
	free(cS)

	# Recover the physical, W-orthonormal modes from the transformed ones
	if weighted:
		if complex_out:
			for i in range(M):
				for iblk in range(nBlks):
					for ifreq in range(nf):
						Pc[i + M*iblk,ifreq] = Pc[i + M*iblk,ifreq]/W_sqrt[i]
		else:
			for i in range(M):
				for iblk in range(nBlks):
					for ifreq in range(nf):
						P[i + M*iblk,ifreq] = P[i + M*iblk,ifreq]/W_sqrt[i]
	free(W_sqrt)

	# Sort
	cr_start('SPOD.sort',0)
	if complex_out:
		_csort(&L[0,0],&Pc[0,0],&A[0,0],&f[0],M,nBlks,nf)
	else:
		_ssort(&L[0,0],&P[0,0],&A[0,0],&f[0],M,nBlks,nf)
	cr_stop('SPOD.sort',0)

	return L, (Pc if complex_out else P), f, A

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _drun(double[:,:] X, double[:] t, int nDFT, int nolap, int remove_mean, double[:] W, bint complex_out):
	'''
	Run SPOD analysis of a matrix X.

	Inputs:
		- X[ndims*nmesh,nt]: data matrix
		- dt:                timestep between adjacent snapshots
		- npwin:             number of points in each window (0 will set default value: ~10% nt)
		- nolap:             number of overlap points between windows (0 will set default value: 50% nwin)
		- remove_mean:       whether or not to remove the mean flow
		- W[ndims*nmesh]:    diagonal of the inner-product weight matrix (energy norm); None for no weighting
		- complex_out:       whether to keep the complex modes or store only their real part

	Returns:
		- L:  modal energy spectra.
		- P:  SPOD modes (complex if complex_out, real otherwise), whose spatial dimensions are identical to those of X.
		- f:  frequency vector.
		- A:  block-wise SPOD expansion coefficients, complex, of shape (nBlks*nBlks,nf); row r*nBlks+b pairs mode rank r+1
		      with block b+1 at each frequency (columns sorted by decreasing modal energy, as in P).
	''' 
	cdef int i, iblk, ifreq, ip, i0, r, nBlks, nf, M = X.shape[0], N = X.shape[1]
	cdef double winWeight, sqnBlks, dt = t[1] - t[0]

	cdef double *window
	cdef double *X_mean
	cdef double *Xf
	cdef double *Y
	cdef np.complex128_t *qk
	cdef np.complex128_t *Q
	cdef np.complex128_t *U
	cdef double *S
	cdef np.complex128_t *V
	cdef np.complex128_t *qf
	cdef np.complex128_t *cS
	cdef bint weighted
	cdef double *W_sqrt

	# Output arrays
	cdef np.ndarray[np.double_t,ndim=2] L
	cdef np.ndarray[np.double_t,ndim=2] P
	cdef np.ndarray[np.complex128_t,ndim=2] Pc
	cdef np.ndarray[np.double_t,ndim=1] f
	cdef np.ndarray[np.complex128_t,ndim=2] A

	# Deal with the window gain
	if nDFT == 0: 
		nDFT = <int>(pow(2,floor(log2(N/10))))
	# Allocate vector
	window = <double*>malloc(nDFT*sizeof(double))
	# Compute Hamming window
	c_dhammwin(window,nDFT)

	# Correction for FFT window gain
	winWeight = 1.0/c_dvector_mean(window,0,nDFT)

	if nolap == 0:
		nolap = <int>(floor(nDFT/2))

	nBlks = <int>(floor((N-nolap)/(nDFT-nolap)))

	# At least one block must fit in the record
	if nBlks < 1:
		raiseError('SPOD.run: number of blocks (%d) is lower than 1! At least nDFT (%d) snapshots are needed to fit one window, but the record has %d. Reduce nDFT/nolap.'%(nBlks,nDFT,N))

	# The block SVD (TSQR) requires nBlks <= M (spatial points)
	if nBlks > M:
		raiseError('SPOD.run: number of blocks (%d) exceeds the number of spatial points (%d)! Reduce nDFT/nolap to obtain fewer blocks.' % (nBlks,M))

	# Remove temporal mean
	Y = <double*>malloc(M*N*sizeof(double))
	if remove_mean:
		cr_start('SPOD.temporal_mean',0)
		X_mean = <double*>malloc(M*sizeof(double))
		# Compute temporal mean
		c_dtemporal_mean(X_mean,&X[0,0],M,N)
		# Compute substract temporal mean
		c_dsubtract_mean(Y,&X[0,0],X_mean,M,N)
		free(X_mean)
		cr_stop('SPOD.temporal_mean',0)
	else:
		memcpy(Y,&X[0,0],M*N*sizeof(double))

	# Inner-product weight (energy norm): diagonal of the weight matrix W.
	# The data is scaled by the square root of the diagonal of W so that the
	# plain SVD below yields the modal energies in the W inner product.
	# Providing a valid weight vector is the user's responsibility.
	weighted = W is not None
	W_sqrt = NULL
	if weighted:
		# Square root of the diagonal of W
		W_sqrt = <double*>malloc(M*sizeof(double))
		for i in range(M):
			W_sqrt[i] = sqrt(W[i])
		# Scale the data rows
		for i in range(M):
			for j in range(N):
				Y[N*i + j] = Y[N*i + j]*W_sqrt[i]

	# Set frequency axis
	nf = <int>(ceil(nDFT/2)) + 1

	f = np.zeros((nf,)       ,dtype=np.double)
	L = np.zeros((nf,nBlks)  ,dtype=np.double)
	A = np.zeros((nBlks*nBlks,nf),dtype=np.complex128)
	if complex_out:
		Pc = np.zeros((M*nBlks,nf),dtype=np.complex128)
	else:
		P  = np.zeros((M*nBlks,nf),dtype=np.double)

	# Set frequency axis
	for i in range(nf):
		f[i] = <double>(i)/dt/<double>(nDFT)

	# Allocate memory
	Xf = <double*>malloc(nDFT*sizeof(double))
	qk = <np.complex128_t*>malloc(M*nf*sizeof(np.complex128_t))
	Q  = <np.complex128_t*>malloc(M*nf*nBlks*sizeof(np.complex128_t))
	cr_start('SPOD.fft',0)
	for iblk in range(nBlks):
		i0 = iblk*(nDFT - nolap)
		for ip in range(M):
			# Populate Xf
			for i in range(nDFT):
				Xf[i] = Y[N*ip + (i + i0)] * window[i]
			# FFT on Xf
			_dfft(&qk[nf*ip],Xf,winWeight,nDFT,nf)
			# Multiply qk
			for i in range(1,nf-1):
				qk[nf*ip + i] *= 2.0
		# Populate Q
		for ip in range(M):
			for i in range(nf):
				Q[nf*nBlks*ip + nBlks*i + iblk] = qk[nf*ip + i]
	cr_stop('SPOD.fft',0)

	free(qk)
	free(window)
	free(Xf)

	# Allocate memory
	qf = <np.complex128_t*>malloc(M*nBlks*sizeof(np.complex128_t))
	U  = <np.complex128_t*>malloc(M*nBlks*sizeof(np.complex128_t))
	S  = <double*>malloc(nBlks*sizeof(double))
	V  = <np.complex128_t*>malloc(nBlks*nBlks*sizeof(np.complex128_t))
	cS = <np.complex128_t*>malloc(nBlks*sizeof(np.complex128_t))
	sqnBlks = sqrt(<double>nBlks)

	cr_start('SPOD.SVD',0)
	for ifreq in range(nf):
		# Load block in qf
		for i in range(M):
			for iblk in range(nBlks):
				qf[nBlks*i + iblk] = Q[nf*nBlks*i + nBlks*ifreq + iblk]/sqrt(nBlks)
		# Run SVD
		c_ztsqr_svd(U,S,V,qf,M,nBlks)
		# Store P, keeping the complex modes or only their real part depending on complex_out
		if complex_out:
			for i in range(M):
				for iblk in range(nBlks):
					Pc[i + M*iblk,ifreq] = U[nBlks*i + iblk]
		else:
			for i in range(M):
				for iblk in range(nBlks):
					P[i + M*iblk,ifreq] = creal(U[nBlks*i + iblk])
		# Store L
		for iblk in range(nBlks):
			L[ifreq,iblk] = S[iblk]*S[iblk]
		# Store the block-wise expansion coefficients A = sqrt(nBlks)*diag(S)*VT,
		# so that the Fourier realizations verify Q = P*A (per frequency).
		# The rows of V are scaled by sqrt(nBlks)*S (vecmat) and the
		# result is stored as the column ifreq of A
		for r in range(nBlks):
			cS[r] = sqnBlks*S[r]
		c_zvecmat(cS,V,nBlks,nBlks)
		for i in range(nBlks*nBlks):
			A[i,ifreq] = V[i]
	cr_stop('SPOD.SVD',0)

	free(qf)
	free(Q)
	free(U)
	free(S)
	free(V)
	free(cS)

	# Recover the physical, W-orthonormal modes from the transformed ones
	if weighted:
		if complex_out:
			for i in range(M):
				for iblk in range(nBlks):
					for ifreq in range(nf):
						Pc[i + M*iblk,ifreq] = Pc[i + M*iblk,ifreq]/W_sqrt[i]
		else:
			for i in range(M):
				for iblk in range(nBlks):
					for ifreq in range(nf):
						P[i + M*iblk,ifreq] = P[i + M*iblk,ifreq]/W_sqrt[i]
	free(W_sqrt)

	# Sort
	cr_start('SPOD.sort',0)
	if complex_out:
		_zsort(&L[0,0],&Pc[0,0],&A[0,0],&f[0],M,nBlks,nf)
	else:
		_dsort(&L[0,0],&P[0,0],&A[0,0],&f[0],M,nBlks,nf)
	cr_stop('SPOD.sort',0)

	return L, (Pc if complex_out else P), f, A

@cr('SPOD.run')
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def run(real[:,:] X, real[:] t, int nDFT=0, int nolap=0, remove_mean=True, W=None, complex=False):
	r'''
	Run SPOD analysis of a matrix X.

	Args:
		X (np.ndarray): data matrix.
		t (np.ndarray): times at which the snapshots of X were collected
		nDFT (int, optional): number of points in each window (0 will set default value: ~10% nt)
		nolap (int, optional): number of overlap points between windows (0 will set default value: 50% nwin)
		remove_mean (bool, optional): whether or not to remove the mean flow (default, ``True``)
		W (np.ndarray, optional): 1D array with the diagonal of the inner-product weight matrix
		complex (bool, optional): if ``True`` the modes are returned in their complex form, if ``False`` only their real part is stored (default, ``False``)

	Returns:
		[(np.ndarray), (np.ndarray), (np.ndarray), (np.ndarray)]: where the first array is L, the modal energy spectra, the second array is  P, SPOD modes (complex if ``complex`` is true, real otherwise), whose spatial dimensions are identical to those of X, the third array is f, the frequency vectors and the fourth array is A, the block-wise SPOD expansion coefficients (complex, of shape ``(nBlks*nBlks,nf)``; row ``r*nBlks+b`` pairs mode rank ``r+1`` with block ``b+1`` at each frequency, with the columns sorted by decreasing modal energy as in ``P``). ``A`` is required to reconstruct the flow with :func:`SPOD.reconstruct`.
	''' 
	# Ensure C-contiguous input (C routines assume a dense layout)
	X = np.ascontiguousarray(X)
	t = np.ascontiguousarray(t)

	if real is double:
		X = np.ascontiguousarray(X,dtype=np.double)
		W = None if W is None else np.ascontiguousarray(W,dtype=np.double)
		return _drun(X,t,nDFT,nolap,remove_mean,W,complex)
	else:
		X = np.ascontiguousarray(X,dtype=np.float32)
		W = None if W is None else np.ascontiguousarray(W,dtype=np.float32)
		return _srun(X,t,nDFT,nolap,remove_mean,W,complex)


## SPOD reconstruct method
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _creconstruct(np.complex64_t[:,:] P, np.complex64_t[:,:] A, np.int64_t[:] idx, int nBlks, int nDFT, int nolap, int nmod):
	'''
	Reconstruct the flow given the SPOD decomposition matrices P and A
	returned by run with complex=True.

	Inputs:
		- P(M*nBlks,nf)     are the complex SPOD modes (mode rank r+1 occupies rows M*r to M*(r+1)-1).
		- A(nBlks*nBlks,nf) are the block-wise expansion coefficients (row r*nBlks+b pairs mode rank r+1 with block b+1).
		- idx(nf)           natural frequency bin of each column of P and A (sorted by decreasing modal energy in run).
		- nBlks             number of blocks (temporal windows).
		- nDFT              number of points in each window.
		- nolap             number of overlapping snapshots between windows.
		- nmod              number of modes (ranks) used in the reconstruction.

	Outputs:
		- X(M,nt)  is the reconstructed flow, nt = nDFT*nBlks-(nBlks-1)*nolap.
	'''
	cdef int i0, j, k, r, b, ip, jb, nf, M, nt
	cdef float winWeight, xval
	cdef float *window
	cdef float *wGlob
	cdef float *alpha
	cdef np.complex64_t *qb
	cdef np.complex64_t *qo
	cdef np.ndarray[np.float32_t,ndim=2] X

	nf  = P.shape[1]
	M   = P.shape[0]//nBlks
	nt  = nDFT*nBlks - (nBlks-1)*nolap

	# Hamming window and gain, recomputed exactly as in run
	window = <float*>malloc(nDFT*sizeof(float))
	c_shammwin(window,nDFT)
	winWeight = 1.0/c_svector_mean(window,0,nDFT)

	# Output and work arrays
	X     = np.zeros((M,nt),dtype=np.float32)
	wGlob = <float*>malloc(nt*sizeof(float))
	alpha = <float*>malloc(nDFT*sizeof(float))
	qb    = <np.complex64_t*>malloc(nDFT*sizeof(np.complex64_t))
	qo    = <np.complex64_t*>malloc(nDFT*sizeof(np.complex64_t))
	memset(wGlob,0,nt*sizeof(float))

	for b in range(nBlks):
		# Time index for present block
		i0 = b*(nDFT - nolap)
		if i0 + nDFT > nt: i0 = nt - nDFT
		# Weight of the present block in the window-weighted average of the
		# overlapping segments (eq. A1 in Nekkanti & Schmidt, JFM 926, A26, 2021)
		for k in range(nDFT):
			alpha[k] = window[k]/(wGlob[i0+k] + window[k]) if wGlob[i0+k] != 0 else 1.0
		for ip in range(M):
			# Reconstruct the Fourier realization of the block: Q = P*A.
			# The columns of P and A are sorted by decreasing modal energy,
			# so each column j is scattered to its natural frequency bin idx[j]
			for j in range(nDFT):
				qb[j] = 0
			for r in range(nmod):
				for j in range(nf):
					jb = idx[j]
					qb[jb] = qb[jb] + P[ip + M*r,j]*A[r*nBlks + b,j]
			# Undo the doubling of the interior bins of the one-sided spectrum
			for j in range(1,nf-1):
				qb[j] *= <float>(0.5)
			# Complete the spectrum by conjugate symmetry (real signal)
			for j in range(nf,nDFT):
				qb[j] = conjf(qb[nDFT-j])
			# Inverse FFT and window division: since the forward transform
			# computes Q = (winWeight/nDFT)*FFT(window*x), the backward
			# transform verifies window*x = BFFT(Q)/winWeight
			c_cifft1D(qo,qb,nDFT)
			for k in range(nDFT):
				xval     = crealf(qo[k])/(winWeight*window[k])
				X[ip,i0+k] = alpha[k]*xval + (1.0-alpha[k])*X[ip,i0+k]
		# Accumulate the window weight of the present block
		for k in range(nDFT):
			wGlob[i0+k] = wGlob[i0+k] + window[k]

	# Free memory
	free(window)
	free(wGlob)
	free(alpha)
	free(qb)
	free(qo)
	# Return
	return X

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zreconstruct(np.complex128_t[:,:] P, np.complex128_t[:,:] A, np.int64_t[:] idx, int nBlks, int nDFT, int nolap, int nmod):
	'''
	Reconstruct the flow given the SPOD decomposition matrices P and A
	returned by run with complex=True.

	Inputs:
		- P(M*nBlks,nf)     are the complex SPOD modes (mode rank r+1 occupies rows M*r to M*(r+1)-1).
		- A(nBlks*nBlks,nf) are the block-wise expansion coefficients (row r*nBlks+b pairs mode rank r+1 with block b+1).
		- idx(nf)           natural frequency bin of each column of P and A (sorted by decreasing modal energy in run).
		- nBlks             number of blocks (temporal windows).
		- nDFT              number of points in each window.
		- nolap             number of overlapping snapshots between windows.
		- nmod              number of modes (ranks) used in the reconstruction.

	Outputs:
		- X(M,nt)  is the reconstructed flow, nt = nDFT*nBlks-(nBlks-1)*nolap.
	'''
	cdef int i0, j, k, r, b, ip, jb, nf, M, nt
	cdef double winWeight, xval
	cdef double *window
	cdef double *wGlob
	cdef double *alpha
	cdef np.complex128_t *qb
	cdef np.complex128_t *qo
	cdef np.ndarray[np.double_t,ndim=2] X

	nf  = P.shape[1]
	M   = P.shape[0]//nBlks
	nt  = nDFT*nBlks - (nBlks-1)*nolap

	# Hamming window and gain, recomputed exactly as in run
	window = <double*>malloc(nDFT*sizeof(double))
	c_dhammwin(window,nDFT)
	winWeight = 1.0/c_dvector_mean(window,0,nDFT)

	# Output and work arrays
	X     = np.zeros((M,nt),dtype=np.double)
	wGlob = <double*>malloc(nt*sizeof(double))
	alpha = <double*>malloc(nDFT*sizeof(double))
	qb    = <np.complex128_t*>malloc(nDFT*sizeof(np.complex128_t))
	qo    = <np.complex128_t*>malloc(nDFT*sizeof(np.complex128_t))
	memset(wGlob,0,nt*sizeof(double))

	for b in range(nBlks):
		# Time index for present block
		i0 = b*(nDFT - nolap)
		if i0 + nDFT > nt: i0 = nt - nDFT
		# Weight of the present block in the window-weighted average of the
		# overlapping segments (eq. A1 in Nekkanti & Schmidt, JFM 926, A26, 2021)
		for k in range(nDFT):
			alpha[k] = window[k]/(wGlob[i0+k] + window[k]) if wGlob[i0+k] != 0 else 1.0
		for ip in range(M):
			# Reconstruct the Fourier realization of the block: Q = P*A.
			# The columns of P and A are sorted by decreasing modal energy,
			# so each column j is scattered to its natural frequency bin idx[j]
			for j in range(nDFT):
				qb[j] = 0
			for r in range(nmod):
				for j in range(nf):
					jb = idx[j]
					qb[jb] = qb[jb] + P[ip + M*r,j]*A[r*nBlks + b,j]
			# Undo the doubling of the interior bins of the one-sided spectrum
			for j in range(1,nf-1):
				qb[j] *= 0.5
			# Complete the spectrum by conjugate symmetry (real signal)
			for j in range(nf,nDFT):
				qb[j] = conj(qb[nDFT-j])
			# Inverse FFT and window division: since the forward transform
			# computes Q = (winWeight/nDFT)*FFT(window*x), the backward
			# transform verifies window*x = BFFT(Q)/winWeight
			c_zifft1D(qo,qb,nDFT)
			for k in range(nDFT):
				xval     = creal(qo[k])/(winWeight*window[k])
				X[ip,i0+k] = alpha[k]*xval + (1.0-alpha[k])*X[ip,i0+k]
		# Accumulate the window weight of the present block
		for k in range(nDFT):
			wGlob[i0+k] = wGlob[i0+k] + window[k]

	# Free memory
	free(window)
	free(wGlob)
	free(alpha)
	free(qb)
	free(qo)
	# Return
	return X

@cr('SPOD.reconstruct')
def reconstruct(P, A, f, nDFT:int=0, nolap:int=0, nmod:int=-1, freqs=None, fmin=None, fmax=None):
	r'''
	Reconstruct the flow given the SPOD decomposition matrices P and A
	returned by :func:`SPOD.run` with ``complex=True``. The reconstruction
	inverts the windowed Fourier transform block by block, using the
	window-weighted average of equation (A1) in Nekkanti & Schmidt,
	JFM 926, A26, 2021 in the overlapping regions.

	Args:
		P (np.ndarray): of size (M*nBlks,nf), the complex SPOD modes.
		A (np.ndarray): of size (nBlks*nBlks,nf), the block-wise SPOD expansion coefficients.
		f (np.ndarray): of size (nf,), the frequency vector returned by ``run``, in the same (energy-sorted) column order as P and A; it is used to recover the natural frequency bin of each column.
		nDFT (int, optional): number of points in each window (0 will infer it from the number of frequencies, assuming an even window size as used by ``run``).
		nolap (int, optional): number of overlapping snapshots between windows (0 will set the default value of ``run``: 50% nDFT).
		nmod (int, optional): number of modes (ranks) used in the reconstruction; by default all modes are used (default, ``-1``).
		freqs (list, optional): 1-based positions of the frequencies to reconstruct, in the order of the frequency vector ``f`` (i. e. decreasing modal energy), as in :func:`SPOD.extract_modes`; a physical frequency f0 can be located with ``int(np.argmin(np.abs(f - f0))) + 1``. The band given by ``fmin``/``fmax`` and these positions are intersected (default ``None``, i. e. all frequencies).
		fmin (float, optional): minimum frequency of the band to reconstruct, in the same units as ``f``; the bound is inclusive, with a tiny tolerance absorbing the roundoff of the frequency axis (default ``None``, i. e. no lower bound).
		fmax (float, optional): maximum frequency of the band to reconstruct, in the same units as ``f``; the bound is inclusive, with a tiny tolerance absorbing the roundoff of the frequency axis (default ``None``, i. e. no upper bound).

	Returns:
		(np.ndarray): Reconstructed flow of size (M,nt), with nt = nDFT*nBlks-(nBlks-1)*nolap, with the temporal mean removed (as in ``run``).

	Note:
		The frequency selection is applied by zeroing the columns of A of the frequencies that are not selected, which is equivalent to a band-pass filter of the reconstructed field.
	'''
	# The complex modes are needed to retain the phase of the Fourier realizations
	if not np.iscomplexobj(P) or not np.iscomplexobj(A):
		raiseError('SPOD.reconstruct: P and A must be complex! Re-run SPOD.run with complex=True.')
	# Ensure C-contiguous input (C routines assume a dense layout)
	P = np.ascontiguousarray(P)
	A = np.ascontiguousarray(A)
	if P.dtype != A.dtype:
		raiseError('SPOD.reconstruct: P (%s) and A (%s) must have the same dtype!'%(str(P.dtype),str(A.dtype)))
	if P.ndim != 2 or A.ndim != 2:
		raiseError('SPOD.reconstruct: P and A must be 2D arrays!')
	if A.shape[1] != P.shape[1]:
		raiseError('SPOD.reconstruct: P (%s) and A (%s) must have the same number of frequencies!'%(str(P.shape),str(A.shape)))
	# Number of blocks from the (square) expansion-coefficient matrix
	nBlks = int(round(np.sqrt(A.shape[0])))
	if nBlks < 1 or nBlks*nBlks != A.shape[0]:
		raiseError('SPOD.reconstruct: A must have a square number of rows (nBlks*nBlks), got %d!'%A.shape[0])
	if P.shape[0] % nBlks != 0:
		raiseError('SPOD.reconstruct: the number of rows of P (%d) must be a multiple of the number of blocks (%d)!'%(P.shape[0],nBlks))
	# Number of frequencies
	nf = P.shape[1]
	# Recover the natural frequency bin of each column of P and A from the
	# frequency axis: run sorts the frequencies by decreasing modal energy,
	# and the smallest positive frequency is 1/(dt*nDFT), so that the natural
	# bin of a column is round(f/df)
	if np.iscomplexobj(f):
		raiseError('SPOD.reconstruct: f must be a real array!')
	f = np.ascontiguousarray(f,dtype=np.float64)
	if f.ndim != 1 or f.shape[0] != nf:
		raiseError('SPOD.reconstruct: f must be a 1D array with %d frequencies!'%nf)
	fpos = f[f>0]
	if fpos.size == 0:
		raiseError('SPOD.reconstruct: f must contain at least one positive frequency!')
	idx = np.rint(f/fpos.min()).astype(np.int64)
	if not np.array_equal(np.sort(idx),np.arange(nf,dtype=np.int64)):
		raiseError('SPOD.reconstruct: f is not a valid frequency axis!')
	# Number of points in each window
	if nDFT == 0:
		nDFT = 2*(nf-1)
	if nDFT % 2 != 0:
		raiseError('SPOD.reconstruct: nDFT (%d) must be even!'%nDFT)
	if nf != nDFT//2 + 1:
		raiseError('SPOD.reconstruct: the number of frequencies (%d) is not consistent with nDFT (%d)!'%(nf,nDFT))
	# Number of overlapping snapshots
	if nolap == 0:
		nolap = nDFT//2
	if nolap < 0 or nolap >= nDFT:
		raiseError('SPOD.reconstruct: nolap (%d) must be within 0 and nDFT-1 (%d)!'%(nolap,nDFT-1))
	# Number of modes
	if nmod <= 0 or nmod > nBlks:
		nmod = nBlks
	# Frequency selection: positions are 1-based, as in extract_modes. The
	# selection is applied by zeroing the columns of A of the frequencies
	# that are not selected, which is equivalent to a band-pass filter of
	# the reconstructed field; the full frequency axis f is still needed to
	# recover the natural frequency bin of each column
	if freqs is not None or fmin is not None or fmax is not None:
		sel = np.ones(nf,dtype=bool)
		if freqs is not None:
			fq = np.asarray(freqs,dtype=np.float64).ravel()
			if fq.size > 0:
				if not np.array_equal(np.rint(fq),fq):
					raiseError('SPOD.reconstruct: freqs must contain integer frequency positions!')
				fqi = fq.astype(np.int64)
				if fqi.min() < 1 or fqi.max() > nf:
					raiseError('SPOD.reconstruct: freqs positions must be within 1 and %d!'%nf)
				fsel = np.zeros(nf,dtype=bool)
				fsel[np.unique(fqi)-1] = True
				sel &= fsel
		if fmin is not None or fmax is not None:
			if fmin is not None and fmax is not None and fmin > fmax:
				raiseError('SPOD.reconstruct: fmin (%g) must not be larger than fmax (%g)!'%(fmin,fmax))
			# Inclusive bounds with a tiny relative tolerance, absorbing the
			# roundoff of the frequency axis (e.g. a stored 10.000000000000002)
			if fmin is not None: sel &= f >= fmin - 1e-9*np.abs(fmin)
			if fmax is not None: sel &= f <= fmax + 1e-9*np.abs(fmax)
		if not np.any(sel):
			raiseError('SPOD.reconstruct: the frequency selection does not match any frequency!')
		if not np.all(sel):
			# Zeroing a column of A is exactly equivalent to dropping the
			# frequency from the reconstruction (P*0 = 0); the product
			# creates a new array, so the input A is left untouched
			A = A*sel

	if P.dtype == np.complex128:
		return _zreconstruct(P,A,idx,nBlks,nDFT,nolap,nmod)
	else:
		return _creconstruct(P,A,idx,nBlks,nDFT,nolap,nmod)
