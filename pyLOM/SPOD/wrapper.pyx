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
from libc.math       cimport pow, floor, log2, sqrt
from ..vmmath.cfuncs cimport real, real_complex, real_full
from ..vmmath.cfuncs cimport c_sargsort, c_svector_mean, c_stemporal_mean, c_ssubtract_mean, c_shammwin, c_sfft1D_many, c_cifft1D_many, c_ctsqr_svd, c_cvecmat
from ..vmmath.cfuncs cimport c_dargsort, c_dvector_mean, c_dtemporal_mean, c_dsubtract_mean, c_dhammwin, c_dfft1D_many, c_zifft1D_many, c_ztsqr_svd, c_zvecmat

from ..utils.cr       import cr, cr_block
from ..utils.errors   import raiseError


@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef int _sort(real *L, real *f, int *sigma, int *start, int nBlks, int nf):
	'''
	Order the frequencies by the energy of their first mode, from the largest.
	Equal energies come in reverse order of frequency index, as the Python
	version (stable argsort reversed).
	L(nf,nBlks) and f(nf) are reordered in place. On exit sigma(nf) holds the
	destination of each frequency and start the first element of each cycle
	of sigma; the number of cycles is returned, so that _reorder can apply the
	same permutation to the columns of the other outputs.
	The reordering rotates each cycle of the permutation with a single
	temporary element, so no copy of the outputs is needed.
	'''
	cdef int ii, jj, i, j, k, ncyc
	cdef real tmp, tmp2
	cdef real *v    = <real*>malloc(nf*sizeof(real))
	cdef real *tmpl = <real*>malloc(nBlks*sizeof(real))
	# Energy of the first mode of each frequency
	for ii in range(nf):
		v[ii] = L[nBlks*ii]
	# Indices that sort v in ascending order (start is used as scratch)
	if real is double:
		c_dargsort(v,start,nf)
	else:
		c_sargsort(v,start,nf)
	free(v)
	# Destination of each frequency: the ii-th smallest goes to nf-ii-1
	for ii in range(nf):
		sigma[start[ii]] = nf-ii-1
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
	# Reorder f and L in place, element j of a cycle goes to position sigma[j]
	for ii in range(ncyc):
		i   = start[ii]
		j   = i
		tmp = f[i]
		memcpy(tmpl,&L[nBlks*i],nBlks*sizeof(real))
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
		memcpy(&L[nBlks*i],tmpl,nBlks*sizeof(real))
	free(tmpl)
	return ncyc

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _reorder(real_full *P, int *sigma, int *start, int ncyc, int nrows, int nf):
	'''
	Reorder in place the columns of P(nrows,nf) with the permutation sigma
	and its ncyc cycles, as returned by _sort. Each row (nf contiguous
	elements) is rotated cycle by cycle with a single temporary element.
	'''
	cdef int r, icyc, i, j, k
	cdef real_full tmp, tmp2
	for r in range(nrows):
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


## SPOD run method
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _srun(float[:,::1] X, float[:] t, int nDFT, int nolap, int remove_mean, float[:] W, bint complex_out):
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
	cdef int i, j, iblk, ifreq, ip, i0, r, nBlks, nf, ncyc, M = X.shape[0], N = X.shape[1], retval
	cdef float winWeight, fact, scl, sqnBlks, dt = t[1] - t[0]
	cdef int k
	cdef float *qkr
	cdef float *Qr
	cdef float *Pr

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
	cdef int *sigma
	cdef int *start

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
	# The SVD of each frequency uses TSQR on the (M,nBlks) block
	if 0 < M < nBlks: raiseError(f'SPOD needs at least as many rows as blocks on each rank with rows, but this rank has {M} rows and {nBlks} blocks. Use fewer ranks, or a larger nDFT.')

	# Remove temporal mean
	Y = <float*>malloc(M*N*sizeof(float))
	if remove_mean:
		with cr_block('SPOD.temporal_mean'):
			X_mean = <float*>malloc(M*sizeof(float))
			# Compute temporal mean
			c_stemporal_mean(X_mean,&X[0,0],M,N)
			# Compute and subtract the temporal mean
			c_ssubtract_mean(Y,&X[0,0],X_mean,M,N)
			free(X_mean)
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
	# One-sided spectrum: nDFT//2 + 1 frequencies
	nf = nDFT//2 + 1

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

	# Allocate memory: windowed rows of a block and their spectra
	Xf = <float*>malloc(M*nDFT*sizeof(float))
	qk = <np.complex64_t*>malloc(M*nDFT*sizeof(np.complex64_t))
	Q  = <np.complex64_t*>malloc(M*nf*nBlks*sizeof(np.complex64_t))
	# Scaling of the spectra: window gain, FFT normalization and the
	# 1/sqrt(nBlks) of the SVD, with the interior bins of the one-sided
	# spectrum doubled (all but f = 0 and, for an even nDFT, the Nyquist
	# frequency). The complex values are scaled through their real
	# and imaginary parts (without -ffast-math, a complex product calls the slow, IEEE checked
	# complex multiplication of the C library)
	sqnBlks = <float>sqrt(<double>nBlks)
	fact    = winWeight/<float>(nDFT)/sqnBlks
	qkr     = <float*>qk
	Qr      = <float*>Q
	with cr_block('SPOD.fft'):
		for iblk in range(nBlks):
			i0 = iblk*(nDFT - nolap)
			# Populate Xf with the windowed rows of the block
			for ip in range(M):
				for i in range(nDFT):
					Xf[nDFT*ip + i] = Y[N*ip + (i + i0)] * window[i]
			# FFT of all the rows of the block at once (one plan)
			c_sfft1D_many(qk,Xf,nDFT,M)
			# Scale and populate Q
			for ip in range(M):
				for i in range(nf):
					scl = fact if i == 0 or (i == nf-1 and nDFT % 2 == 0) else <float>(2.0)*fact
					j   = 2*(nf*nBlks*ip + nBlks*i + iblk)
					k   = 2*(nDFT*ip + i)
					Qr[j]   = scl*qkr[k]
					Qr[j+1] = scl*qkr[k+1]

	free(qk)
	free(window)
	free(Xf)
	free(Y)

	# Allocate memory
	qf = <np.complex64_t*>malloc(M*nBlks*sizeof(np.complex64_t))
	U  = <np.complex64_t*>malloc(M*nBlks*sizeof(np.complex64_t))
	S  = <float*>malloc(nBlks*sizeof(float))
	V  = <np.complex64_t*>malloc(nBlks*nBlks*sizeof(np.complex64_t))
	cS = <np.complex64_t*>malloc(nBlks*sizeof(np.complex64_t))

	with cr_block('SPOD.SVD'):
		for ifreq in range(nf):
			# Load block in qf (Q is already scaled by 1/sqrt(nBlks))
			for i in range(M):
				memcpy(&qf[nBlks*i],&Q[nf*nBlks*i + nBlks*ifreq],nBlks*sizeof(np.complex64_t))
			# Run SVD
			retval = c_ctsqr_svd(U,S,V,qf,M,nBlks)
			if not retval == 0: raiseError('Problems computing SVD!')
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

	free(qf)
	free(Q)
	free(U)
	free(S)
	free(V)
	free(cS)

	# Recover the physical, W-orthonormal modes from the transformed ones
	if weighted:
		if complex_out:
			# Through the real and imaginary parts, as in the FFT scaling
			Pr = <float*>&Pc[0,0]
			for i in range(M):
				scl = 1.0/W_sqrt[i]
				for iblk in range(nBlks):
					for ifreq in range(2*nf):
						Pr[2*nf*(i + M*iblk) + ifreq] *= scl
		else:
			for i in range(M):
				for iblk in range(nBlks):
					for ifreq in range(nf):
						P[i + M*iblk,ifreq] = P[i + M*iblk,ifreq]/W_sqrt[i]
		free(W_sqrt)

	# Sort
	with cr_block('SPOD.sort'):
		sigma = <int*>malloc(nf*sizeof(int))
		start = <int*>malloc(nf*sizeof(int))
		ncyc  = _sort(&L[0,0],&f[0],sigma,start,nBlks,nf)
		if complex_out:
			_reorder(&Pc[0,0],sigma,start,ncyc,M*nBlks,nf)
		else:
			_reorder(&P[0,0],sigma,start,ncyc,M*nBlks,nf)
		_reorder(&A[0,0],sigma,start,ncyc,nBlks*nBlks,nf)
		free(sigma)
		free(start)

	return L, (Pc if complex_out else P), f, A

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _drun(double[:,::1] X, double[:] t, int nDFT, int nolap, int remove_mean, double[:] W, bint complex_out):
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
	cdef int i, j, iblk, ifreq, ip, i0, r, nBlks, nf, ncyc, M = X.shape[0], N = X.shape[1], retval
	cdef double winWeight, fact, scl, sqnBlks, dt = t[1] - t[0]
	cdef int k
	cdef double *qkr
	cdef double *Qr
	cdef double *Pr

	cdef double *window
	cdef double *X_mean
	cdef double *Xf
	cdef double *Y
	cdef double *S
	cdef np.complex128_t *qk
	cdef np.complex128_t *Q
	cdef np.complex128_t *U
	cdef np.complex128_t *V
	cdef np.complex128_t *qf
	cdef np.complex128_t *cS
	cdef bint weighted
	cdef double *W_sqrt
	cdef int *sigma
	cdef int *start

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
	# The SVD of each frequency uses TSQR on the (M,nBlks) block
	if 0 < M < nBlks: raiseError(f'SPOD needs at least as many rows as blocks on each rank with rows, but this rank has {M} rows and {nBlks} blocks. Use fewer ranks, or a larger nDFT.')

	# Remove temporal mean
	Y = <double*>malloc(M*N*sizeof(double))
	if remove_mean:
		with cr_block('SPOD.temporal_mean'):
			X_mean = <double*>malloc(M*sizeof(double))
			# Compute temporal mean
			c_dtemporal_mean(X_mean,&X[0,0],M,N)
			# Compute and subtract the temporal mean
			c_dsubtract_mean(Y,&X[0,0],X_mean,M,N)
			free(X_mean)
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
	# One-sided spectrum: nDFT//2 + 1 frequencies
	nf = nDFT//2 + 1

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

	# Allocate memory: windowed rows of a block and their spectra
	Xf = <double*>malloc(M*nDFT*sizeof(double))
	qk = <np.complex128_t*>malloc(M*nDFT*sizeof(np.complex128_t))
	Q  = <np.complex128_t*>malloc(M*nf*nBlks*sizeof(np.complex128_t))
	# Scaling of the spectra: window gain, FFT normalization and the
	# 1/sqrt(nBlks) of the SVD, with the interior bins of the one-sided
	# spectrum doubled (all but f = 0 and, for an even nDFT, the Nyquist
	# frequency). The complex values are scaled through their real
	# and imaginary parts (without -ffast-math, a complex product calls the slow, IEEE checked
	# complex multiplication of the C library)
	sqnBlks = <double>sqrt(<double>nBlks)
	fact    = winWeight/<double>(nDFT)/sqnBlks
	qkr     = <double*>qk
	Qr      = <double*>Q
	with cr_block('SPOD.fft'):
		for iblk in range(nBlks):
			i0 = iblk*(nDFT - nolap)
			# Populate Xf with the windowed rows of the block
			for ip in range(M):
				for i in range(nDFT):
					Xf[nDFT*ip + i] = Y[N*ip + (i + i0)] * window[i]
			# FFT of all the rows of the block at once (one plan)
			c_dfft1D_many(qk,Xf,nDFT,M)
			# Scale and populate Q
			for ip in range(M):
				for i in range(nf):
					scl = fact if i == 0 or (i == nf-1 and nDFT % 2 == 0) else <double>(2.0)*fact
					j   = 2*(nf*nBlks*ip + nBlks*i + iblk)
					k   = 2*(nDFT*ip + i)
					Qr[j]   = scl*qkr[k]
					Qr[j+1] = scl*qkr[k+1]

	free(qk)
	free(window)
	free(Xf)
	free(Y)

	# Allocate memory
	qf = <np.complex128_t*>malloc(M*nBlks*sizeof(np.complex128_t))
	U  = <np.complex128_t*>malloc(M*nBlks*sizeof(np.complex128_t))
	S  = <double*>malloc(nBlks*sizeof(double))
	V  = <np.complex128_t*>malloc(nBlks*nBlks*sizeof(np.complex128_t))
	cS = <np.complex128_t*>malloc(nBlks*sizeof(np.complex128_t))

	with cr_block('SPOD.SVD'):
		for ifreq in range(nf):
			# Load block in qf (Q is already scaled by 1/sqrt(nBlks))
			for i in range(M):
				memcpy(&qf[nBlks*i],&Q[nf*nBlks*i + nBlks*ifreq],nBlks*sizeof(np.complex128_t))
			# Run SVD
			retval = c_ztsqr_svd(U,S,V,qf,M,nBlks)
			if not retval == 0: raiseError('Problems computing SVD!')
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

	free(qf)
	free(Q)
	free(U)
	free(S)
	free(V)
	free(cS)

	# Recover the physical, W-orthonormal modes from the transformed ones
	if weighted:
		if complex_out:
			# Through the real and imaginary parts, as in the FFT scaling
			Pr = <double*>&Pc[0,0]
			for i in range(M):
				scl = 1.0/W_sqrt[i]
				for iblk in range(nBlks):
					for ifreq in range(2*nf):
						Pr[2*nf*(i + M*iblk) + ifreq] *= scl
		else:
			for i in range(M):
				for iblk in range(nBlks):
					for ifreq in range(nf):
						P[i + M*iblk,ifreq] = P[i + M*iblk,ifreq]/W_sqrt[i]
		free(W_sqrt)

	# Sort
	with cr_block('SPOD.sort'):
		sigma = <int*>malloc(nf*sizeof(int))
		start = <int*>malloc(nf*sizeof(int))
		ncyc  = _sort(&L[0,0],&f[0],sigma,start,nBlks,nf)
		if complex_out:
			_reorder(&Pc[0,0],sigma,start,ncyc,M*nBlks,nf)
		else:
			_reorder(&P[0,0],sigma,start,ncyc,M*nBlks,nf)
		_reorder(&A[0,0],sigma,start,ncyc,nBlks*nBlks,nf)
		free(sigma)
		free(start)

	return L, (Pc if complex_out else P), f, A

@cr('SPOD.run')
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def run(real[:,::1] X, real[:] t, int nDFT=0, int nolap=0, int remove_mean=True, real[:] W=None, complex=False):
	r'''
	Spectral proper orthogonal decomposition (Welch method) of a snapshot matrix.

	The rows of X (points times components) are distributed over the MPI ranks;
	the snapshots are the columns, equispaced in time. The frequencies are sorted
	by the energy of their first mode, from the largest.

	Args:
		X (np.ndarray): Local rows of the snapshot matrix (M,N).
		t (np.ndarray): Instants of the snapshots (N,).
		nDFT (int, optional): Number of snapshots of each block; 0 takes the largest power of 2 not above N/10 (default: ``0``).
		nolap (int, optional): Number of snapshots shared by consecutive blocks; 0 takes half of nDFT (default: ``0``).
		remove_mean (bool, optional): Subtract the temporal mean before the decomposition (default: ``True``).
		W (np.ndarray, optional): Local rows of the diagonal of the inner product weight matrix (M,); no weighting when None (default: ``None``).
		complex (bool, optional): Return the complex modes instead of their real part (default: ``False``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Modal energy L (nf,nBlks), local rows of the modes P (M*nBlks,nf), complex if ``complex`` is True and their real part otherwise, with the M rows of block b in rows b*M to (b+1)*M - 1, frequencies f (nf,) and block expansion coefficients A (nBlks*nBlks,nf), complex, where row r*nBlks + b pairs mode r with block b. The columns of P, A and L are sorted as f. A is needed by :func:`reconstruct`.
	'''
	if real is double:
		return _drun(X,t,nDFT,nolap,remove_mean,W,complex)
	else:
		return _srun(X,t,nDFT,nolap,remove_mean,W,complex)


## SPOD reconstruct method
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _creconstruct(np.complex64_t[:,::1] P, np.complex64_t[:,::1] A, np.int64_t[::1] idx, np.int64_t[::1] cols, int nBlks, int nDFT, int nolap, int nmod):
	'''
	Reconstruct the flow given the SPOD decomposition matrices P and A
	returned by run with complex=True.

	Inputs:
		- P(M*nBlks,nc)     are the complex SPOD modes (mode rank r+1 occupies rows M*r to M*(r+1)-1).
		- A(nBlks*nBlks,nc) are the block-wise expansion coefficients (row r*nBlks+b pairs mode rank r+1 with block b+1).
		- idx(nf)           natural frequency bin of each frequency of f (sorted by decreasing modal energy in run), whose first nc entries are the columns of P and A.
		- cols(ncols)       columns of P and A (frequencies) used in the reconstruction.
		- nBlks             number of blocks (temporal windows).
		- nDFT              number of points in each window.
		- nolap             number of overlapping snapshots between windows.
		- nmod              number of modes (ranks) used in the reconstruction.

	Outputs:
		- X(M,nt)  is the reconstructed flow, nt = nDFT*nBlks-(nBlks-1)*nolap.

	The points are processed in chunks: the rows of P of each point are read
	once for all the blocks, and the inverse FFT of all the blocks of the
	points of a chunk is computed at once (one plan per chunk).
	'''
	cdef int i0, j, c, k, r, b, ip, ip0, ipc, npc, mc, nf, iend, M, nt, ncols = cols.shape[0]
	cdef float winWeight
	cdef float *window
	cdef float *wGlob
	cdef float *alpha
	cdef float *iwin
	cdef int *i0s
	cdef np.complex64_t *qb
	cdef np.complex64_t *qo
	cdef float *qr
	cdef float *pr
	cdef float *ar
	cdef float *orr
	cdef np.ndarray[np.float32_t,ndim=2] X

	nf  = nDFT//2 + 1 # size of the one-sided spectrum (P can have fewer columns)
	M   = P.shape[0]//nBlks
	nt  = nDFT*nBlks - (nBlks-1)*nolap
	# Interior bins, doubled in the one-sided spectrum by run: all but f = 0
	# and, for an even nDFT, the Nyquist frequency
	iend = nf if nDFT % 2 else nf-1

	# Hamming window and gain, recomputed exactly as in run
	window = <float*>malloc(nDFT*sizeof(float))
	c_shammwin(window,nDFT)
	winWeight = 1.0/c_svector_mean(window,0,nDFT)
	# Since the forward transform computes Q = (winWeight/nDFT)*FFT(window*x),
	# the backward transform verifies x = BFFT(Q)/(winWeight*window)
	iwin = <float*>malloc(nDFT*sizeof(float))
	for k in range(nDFT):
		iwin[k] = 1.0/(winWeight*window[k])

	# Start and weight of each block in the window-weighted average of the
	# overlapping segments (eq. A1 in Nekkanti & Schmidt, JFM 926, A26, 2021);
	# they do not depend on the point
	i0s   = <int*>malloc(nBlks*sizeof(int))
	alpha = <float*>malloc(nBlks*nDFT*sizeof(float))
	wGlob = <float*>malloc(nt*sizeof(float))
	memset(wGlob,0,nt*sizeof(float))
	for b in range(nBlks):
		i0 = b*(nDFT - nolap)
		if i0 + nDFT > nt: i0 = nt - nDFT
		i0s[b] = i0
		for k in range(nDFT):
			alpha[nDFT*b + k] = window[k]/(wGlob[i0+k] + window[k]) if wGlob[i0+k] != 0 else 1.0
			wGlob[i0+k]       = wGlob[i0+k] + window[k]
	free(wGlob)

	# Output and work arrays: qb and qo hold the spectra of all the blocks of
	# the points of a chunk and their inverse transforms; the chunk size keeps
	# each of them within 2^18 complex values
	X  = np.zeros((M,nt),dtype=np.float32)
	mc = max(1,min(M,(1 << 18)//(nBlks*nDFT)))
	qb = <np.complex64_t*>malloc(mc*nBlks*nDFT*sizeof(np.complex64_t))
	qo = <np.complex64_t*>malloc(mc*nBlks*nDFT*sizeof(np.complex64_t))

	for ip0 in range(0,M,mc):
		npc = min(mc,M-ip0)
		memset(qb,0,npc*nBlks*nDFT*sizeof(np.complex64_t))
		for ipc in range(npc):
			ip = ip0 + ipc
			# Reconstruct the Fourier realization of each block: Q = P*A.
			# The columns of P and A are sorted by decreasing modal energy,
			# so each column j is scattered to its natural frequency bin idx[j].
			# The complex products are written with the real and imaginary
			# parts (without -ffast-math, a complex product calls the slow, IEEE checked complex
			# multiplication of the C library)
			for r in range(nmod):
				pr = <float*>&P[ip + M*r,0]
				for b in range(nBlks):
					ar = <float*>&A[r*nBlks + b,0]
					qr = <float*>&qb[nDFT*(nBlks*ipc + b)]
					for c in range(ncols):
						j = cols[c]
						k = idx[j]
						qr[2*k]   += pr[2*j]*ar[2*j]   - pr[2*j+1]*ar[2*j+1]
						qr[2*k+1] += pr[2*j]*ar[2*j+1] + pr[2*j+1]*ar[2*j]
			for b in range(nBlks):
				qr = <float*>&qb[nDFT*(nBlks*ipc + b)]
				# Undo the doubling of the interior bins of the one-sided spectrum
				for j in range(2,2*iend):
					qr[j] *= <float>(0.5)
				# Complete the spectrum by conjugate symmetry (real signal)
				for j in range(nf,nDFT):
					qr[2*j]   =  qr[2*(nDFT-j)]
					qr[2*j+1] = -qr[2*(nDFT-j)+1]
		# Inverse FFT of all the blocks of the chunk at once (one plan)
		c_cifft1D_many(qo,qb,nDFT,npc*nBlks)
		# Window division and weighted overlap-add, block after block
		for ipc in range(npc):
			ip = ip0 + ipc
			for b in range(nBlks):
				i0  = i0s[b]
				orr = <float*>&qo[nDFT*(nBlks*ipc + b)]
				for k in range(nDFT):
					X[ip,i0+k] = alpha[nDFT*b + k]*orr[2*k]*iwin[k] + (1.0-alpha[nDFT*b + k])*X[ip,i0+k]

	# Free memory
	free(window)
	free(iwin)
	free(i0s)
	free(alpha)
	free(qb)
	free(qo)
	# Return
	return X

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zreconstruct(np.complex128_t[:,::1] P, np.complex128_t[:,::1] A, np.int64_t[::1] idx, np.int64_t[::1] cols, int nBlks, int nDFT, int nolap, int nmod):
	'''
	Reconstruct the flow given the SPOD decomposition matrices P and A
	returned by run with complex=True.

	Inputs:
		- P(M*nBlks,nc)     are the complex SPOD modes (mode rank r+1 occupies rows M*r to M*(r+1)-1).
		- A(nBlks*nBlks,nc) are the block-wise expansion coefficients (row r*nBlks+b pairs mode rank r+1 with block b+1).
		- idx(nf)           natural frequency bin of each frequency of f (sorted by decreasing modal energy in run), whose first nc entries are the columns of P and A.
		- cols(ncols)       columns of P and A (frequencies) used in the reconstruction.
		- nBlks             number of blocks (temporal windows).
		- nDFT              number of points in each window.
		- nolap             number of overlapping snapshots between windows.
		- nmod              number of modes (ranks) used in the reconstruction.

	Outputs:
		- X(M,nt)  is the reconstructed flow, nt = nDFT*nBlks-(nBlks-1)*nolap.

	The points are processed in chunks: the rows of P of each point are read
	once for all the blocks, and the inverse FFT of all the blocks of the
	points of a chunk is computed at once (one plan per chunk).
	'''
	cdef int i0, j, c, k, r, b, ip, ip0, ipc, npc, mc, nf, iend, M, nt, ncols = cols.shape[0]
	cdef double winWeight
	cdef double *window
	cdef double *wGlob
	cdef double *alpha
	cdef double *iwin
	cdef int *i0s
	cdef np.complex128_t *qb
	cdef np.complex128_t *qo
	cdef double *qr
	cdef double *pr
	cdef double *ar
	cdef double *orr
	cdef np.ndarray[np.double_t,ndim=2] X

	nf  = nDFT//2 + 1 # size of the one-sided spectrum (P can have fewer columns)
	M   = P.shape[0]//nBlks
	nt  = nDFT*nBlks - (nBlks-1)*nolap
	# Interior bins, doubled in the one-sided spectrum by run: all but f = 0
	# and, for an even nDFT, the Nyquist frequency
	iend = nf if nDFT % 2 else nf-1

	# Hamming window and gain, recomputed exactly as in run
	window = <double*>malloc(nDFT*sizeof(double))
	c_dhammwin(window,nDFT)
	winWeight = 1.0/c_dvector_mean(window,0,nDFT)
	# Since the forward transform computes Q = (winWeight/nDFT)*FFT(window*x),
	# the backward transform verifies x = BFFT(Q)/(winWeight*window)
	iwin = <double*>malloc(nDFT*sizeof(double))
	for k in range(nDFT):
		iwin[k] = 1.0/(winWeight*window[k])

	# Start and weight of each block in the window-weighted average of the
	# overlapping segments (eq. A1 in Nekkanti & Schmidt, JFM 926, A26, 2021);
	# they do not depend on the point
	i0s   = <int*>malloc(nBlks*sizeof(int))
	alpha = <double*>malloc(nBlks*nDFT*sizeof(double))
	wGlob = <double*>malloc(nt*sizeof(double))
	memset(wGlob,0,nt*sizeof(double))
	for b in range(nBlks):
		i0 = b*(nDFT - nolap)
		if i0 + nDFT > nt: i0 = nt - nDFT
		i0s[b] = i0
		for k in range(nDFT):
			alpha[nDFT*b + k] = window[k]/(wGlob[i0+k] + window[k]) if wGlob[i0+k] != 0 else 1.0
			wGlob[i0+k]       = wGlob[i0+k] + window[k]
	free(wGlob)

	# Output and work arrays: qb and qo hold the spectra of all the blocks of
	# the points of a chunk and their inverse transforms; the chunk size keeps
	# each of them within 2^18 complex values
	X  = np.zeros((M,nt),dtype=np.double)
	mc = max(1,min(M,(1 << 18)//(nBlks*nDFT)))
	qb = <np.complex128_t*>malloc(mc*nBlks*nDFT*sizeof(np.complex128_t))
	qo = <np.complex128_t*>malloc(mc*nBlks*nDFT*sizeof(np.complex128_t))

	for ip0 in range(0,M,mc):
		npc = min(mc,M-ip0)
		memset(qb,0,npc*nBlks*nDFT*sizeof(np.complex128_t))
		for ipc in range(npc):
			ip = ip0 + ipc
			# Reconstruct the Fourier realization of each block: Q = P*A.
			# The columns of P and A are sorted by decreasing modal energy,
			# so each column j is scattered to its natural frequency bin idx[j].
			# The complex products are written with the real and imaginary
			# parts (without -ffast-math, a complex product calls the slow, IEEE checked complex
			# multiplication of the C library)
			for r in range(nmod):
				pr = <double*>&P[ip + M*r,0]
				for b in range(nBlks):
					ar = <double*>&A[r*nBlks + b,0]
					qr = <double*>&qb[nDFT*(nBlks*ipc + b)]
					for c in range(ncols):
						j = cols[c]
						k = idx[j]
						qr[2*k]   += pr[2*j]*ar[2*j]   - pr[2*j+1]*ar[2*j+1]
						qr[2*k+1] += pr[2*j]*ar[2*j+1] + pr[2*j+1]*ar[2*j]
			for b in range(nBlks):
				qr = <double*>&qb[nDFT*(nBlks*ipc + b)]
				# Undo the doubling of the interior bins of the one-sided spectrum
				for j in range(2,2*iend):
					qr[j] *= <double>(0.5)
				# Complete the spectrum by conjugate symmetry (real signal)
				for j in range(nf,nDFT):
					qr[2*j]   =  qr[2*(nDFT-j)]
					qr[2*j+1] = -qr[2*(nDFT-j)+1]
		# Inverse FFT of all the blocks of the chunk at once (one plan)
		c_zifft1D_many(qo,qb,nDFT,npc*nBlks)
		# Window division and weighted overlap-add, block after block
		for ipc in range(npc):
			ip = ip0 + ipc
			for b in range(nBlks):
				i0  = i0s[b]
				orr = <double*>&qo[nDFT*(nBlks*ipc + b)]
				for k in range(nDFT):
					X[ip,i0+k] = alpha[nDFT*b + k]*orr[2*k]*iwin[k] + (1.0-alpha[nDFT*b + k])*X[ip,i0+k]

	# Free memory
	free(window)
	free(iwin)
	free(i0s)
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
		P (np.ndarray): of size (M*nBlks,nc), the complex SPOD modes; nc can be smaller than nf, e.g. when they were loaded with ``nmod``, and then they are the first nc columns.
		A (np.ndarray): of size (nBlks*nBlks,nc), the block-wise SPOD expansion coefficients, with the same columns as P.
		f (np.ndarray): of size (nf,), the full frequency vector returned by ``run``, whose first nc entries are the frequencies of the columns of P and A (energy-sorted); it is used to recover the natural frequency bin of each column.
		nDFT (int, optional): number of points in each window (0 will infer it from the number of frequencies nf, assuming an even window size as used by ``run``).
		nolap (int, optional): number of overlapping snapshots between windows (0 will set the default value of ``run``: 50% nDFT).
		nmod (int, optional): number of modes (ranks) used in the reconstruction; by default all modes are used (default, ``-1``).
		freqs (list, optional): 1-based positions of the frequencies to reconstruct, in the order of the frequency vector ``f`` (i. e. decreasing modal energy), as in :func:`SPOD.extract_modes`; a physical frequency f0 can be located with ``int(np.argmin(np.abs(f - f0))) + 1``. The band given by ``fmin``/``fmax`` and these positions are intersected (default ``None``, i. e. all frequencies).
		fmin (float, optional): minimum frequency of the band to reconstruct, in the same units as ``f``; the bound is inclusive, with a tiny tolerance absorbing the roundoff of the frequency axis (default ``None``, i. e. no lower bound).
		fmax (float, optional): maximum frequency of the band to reconstruct, in the same units as ``f``; the bound is inclusive, with a tiny tolerance absorbing the roundoff of the frequency axis (default ``None``, i. e. no upper bound).

	Returns:
		(np.ndarray): Reconstructed flow of size (M,nt), with nt = nDFT*nBlks-(nBlks-1)*nolap, with the temporal mean removed (as in ``run``).

	Note:
		Only the selected frequencies (columns of P and A) enter the reconstruction, which is equivalent to a band-pass filter of the reconstructed field.
	'''
	# Number of blocks and columns of P and A (frequencies)
	nBlks = int(round(np.sqrt(A.shape[0])))
	nc    = P.shape[1]
	# Natural frequency bin of each column of P and A: run sorts the
	# frequencies by decreasing modal energy, and the smallest positive
	# frequency is 1/(dt*nDFT), so the natural bin of a column is round(f/df)
	tol = 8*np.finfo(np.asarray(f).dtype).eps
	f   = np.asarray(f,dtype=np.float64)
	idx = np.rint(f/f[f>0].min()).astype(np.int64)
	# Default parameters, as in run
	if nDFT == 0:  nDFT  = 2*(f.shape[0]-1)
	if nolap == 0: nolap = nDFT//2
	if nmod <= 0:  nmod  = nBlks
	# Frequency selection: positions are 1-based, as in extract_modes. Only
	# the selected columns of P and A enter the reconstruction, which is
	# equivalent to a band-pass filter of the reconstructed field; the full
	# frequency axis f is still needed to recover the natural frequency bin
	# of each column
	sel = np.ones(nc,dtype=bool)
	if freqs is not None:
		fsel = np.zeros(nc,dtype=bool)
		fsel[np.asarray(freqs,dtype=np.int64)-1] = True
		sel &= fsel
	# Inclusive bounds with a tiny relative tolerance, a few roundoffs of the
	# precision of f, absorbing the roundoff of the frequency axis
	# (e.g. a stored 10.000000000000002)
	if fmin is not None: sel &= f[:nc] >= fmin - tol*np.abs(fmin)
	if fmax is not None: sel &= f[:nc] <= fmax + tol*np.abs(fmax)
	cols = np.nonzero(sel)[0].astype(np.int64)

	if P.dtype == np.complex128:
		return _zreconstruct(P,A,idx,cols,nBlks,nDFT,nolap,nmod)
	else:
		return _creconstruct(P,A,idx,cols,nBlks,nDFT,nolap,nmod)
