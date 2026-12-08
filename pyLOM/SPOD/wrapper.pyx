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
cdef double complex J = 1j
from libc.stdlib     cimport malloc, free
from libc.string     cimport memcpy, memset
from libc.math       cimport pow, floor, ceil, log2, sqrt
from ..vmmath.cfuncs cimport real, real_complex
from ..vmmath.cfuncs cimport c_sargsort, c_svector_mean, c_stemporal_mean, c_ssubtract_mean, c_shammwin, c_sfft1D, c_ctsqr_svd
from ..vmmath.cfuncs cimport c_dargsort, c_dvector_mean, c_dtemporal_mean, c_dsubtract_mean, c_dhammwin, c_dfft1D, c_ztsqr_svd

from ..utils.cr       import cr, cr_block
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
cdef void _ssort(float *L, float *P, float *f, int M, int nBlks, int nf):
	'''
	Order the frequencies by the energy of their first mode, from the largest.
	Equal energies come in reverse order of frequency index, as the Python
	version (stable argsort reversed).
	L(nf,nBlks), P(M*nBlks,nf) and f(nf) are reordered in place.
	'''
	cdef int ii, jj, isrc
	cdef float *v
	cdef float *Lc
	cdef float *Pc
	cdef float *fc
	cdef int *idx
	v   = <float*>malloc(nf*sizeof(float))
	idx = <int*>malloc(nf*sizeof(int))
	# Copy to v
	for ii in range(nf):
		v[ii] = L[nBlks*ii + 0]
	# Obtain the indices that sort v in ascending order
	c_sargsort(v,idx,nf)
	free(v)
	# Copies of the inputs, so the reordering reads the original values
	Lc = <float*>malloc(nf*nBlks*sizeof(float))
	Pc = <float*>malloc(M*nBlks*nf*sizeof(float))
	fc = <float*>malloc(nf*sizeof(float))
	memcpy(Lc,L,nf*nBlks*sizeof(float))
	memcpy(Pc,P,M*nBlks*nf*sizeof(float))
	memcpy(fc,f,nf*sizeof(float))
	# Reorder L, P and f arrays, from the largest
	for ii in range(nf):
		isrc  = idx[nf-ii-1] # Reversed order
		f[ii] = fc[isrc]
		for jj in range(nBlks):
			L[nBlks*ii + jj] = Lc[nBlks*isrc + jj]
		for jj in range(M*nBlks):
			P[nf*jj + ii] = Pc[nf*jj + isrc]
	free(Lc)
	free(Pc)
	free(fc)
	free(idx)

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _dsort(double *L, double *P, double *f, int M, int nBlks, int nf):
	'''
	Order the frequencies by the energy of their first mode, from the largest.
	Equal energies come in reverse order of frequency index, as the Python
	version (stable argsort reversed).
	L(nf,nBlks), P(M*nBlks,nf) and f(nf) are reordered in place.
	'''
	cdef int ii, jj, isrc
	cdef double *v
	cdef double *Lc
	cdef double *Pc
	cdef double *fc
	cdef int *idx
	v   = <double*>malloc(nf*sizeof(double))
	idx = <int*>malloc(nf*sizeof(int))
	# Copy to v
	for ii in range(nf):
		v[ii] = L[nBlks*ii + 0]
	# Obtain the indices that sort v in ascending order
	c_dargsort(v,idx,nf)
	free(v)
	# Copies of the inputs, so the reordering reads the original values
	Lc = <double*>malloc(nf*nBlks*sizeof(double))
	Pc = <double*>malloc(M*nBlks*nf*sizeof(double))
	fc = <double*>malloc(nf*sizeof(double))
	memcpy(Lc,L,nf*nBlks*sizeof(double))
	memcpy(Pc,P,M*nBlks*nf*sizeof(double))
	memcpy(fc,f,nf*sizeof(double))
	# Reorder L, P and f arrays, from the largest
	for ii in range(nf):
		isrc  = idx[nf-ii-1] # Reversed order
		f[ii] = fc[isrc]
		for jj in range(nBlks):
			L[nBlks*ii + jj] = Lc[nBlks*isrc + jj]
		for jj in range(M*nBlks):
			P[nf*jj + ii] = Pc[nf*jj + isrc]
	free(Lc)
	free(Pc)
	free(fc)
	free(idx)


## SPOD run method
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _srun(float[:,::1] X, float[:] t, int nDFT, int nolap, int remove_mean):
	'''
	Run SPOD analysis of a matrix X.

	Inputs:
		- X[ndims*nmesh,nt]: data matrix
		- dt:                timestep between adjacent snapshots
		- npwin:             number of points in each window (0 will set default value: ~10% nt)
		- nolap:             number of overlap points between windows (0 will set default value: 50% nwin)
		- remove_mean:       whether or not to remove the mean flow

	Returns:
		- L:  modal energy spectra.
		- P:  SPOD modes, whose spatial dimensions are identical to those of X.
		- f:  frequency vector.
	''' 
	cdef int i, iblk, ifreq, ip, i0, nBlks, nf, M = X.shape[0], N = X.shape[1], retval
	cdef float winWeight, dt = t[1] - t[0]

	cdef float *window
	cdef float *X_mean
	cdef float *Xf
	cdef float *Y
	cdef float *S
	cdef np.complex64_t *qk
	cdef np.complex64_t *Q
	cdef np.complex64_t *U
	cdef np.complex64_t *V

	# Output arrays
	cdef np.ndarray[np.float32_t,ndim=2] L
	cdef np.ndarray[np.float32_t,ndim=2] P
	cdef np.ndarray[np.float32_t,ndim=1] f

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
			# Compute substract temporal mean
			c_ssubtract_mean(Y,&X[0,0],X_mean,M,N)
			free(X_mean)
	else:
		memcpy(Y,&X[0,0],M*N*sizeof(float))

	# Set frequency axis
	nf = <int>(ceil(nDFT/2)) + 1

	f = np.zeros((nf,)       ,dtype=np.float32)
	L = np.zeros((nf,nBlks)  ,dtype=np.float32)
	P = np.zeros((M*nBlks,nf),dtype=np.float32)

	# Set frequency axis
	for i in range(nf):
		f[i] = <float>(i)/dt/<float>(nDFT)

	# Allocate memory
	Xf = <float*>malloc(nDFT*sizeof(float))
	qk = <np.complex64_t*>malloc(M*nf*sizeof(np.complex64_t))
	Q  = <np.complex64_t*>malloc(M*nf*nBlks*sizeof(np.complex64_t))
	with cr_block('SPOD.fft'):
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

	free(qk)
	free(window)
	free(Xf)

	# Allocate memory
	qf = <np.complex64_t*>malloc(M*nBlks*sizeof(np.complex64_t))
	U  = <np.complex64_t*>malloc(M*nBlks*sizeof(np.complex64_t))
	S  = <float*>malloc(nBlks*sizeof(float))
	V  = <np.complex64_t*>malloc(nBlks*nBlks*sizeof(np.complex64_t))

	with cr_block('SPOD.SVD'):
		for ifreq in range(nf):
			# Load block in qf
			for i in range(M):
				for iblk in range(nBlks):
					winWeight = sqrt(nBlks) # reused variable
					qf[nBlks*i + iblk] = Q[nf*nBlks*i + nBlks*ifreq + iblk]/winWeight
			# Run SVD
			retval = c_ctsqr_svd(U,S,V,qf,M,nBlks)
			if not retval == 0: raiseError('Problems computing SVD!')
			# Store P
			for i in range(M):
				for iblk in range(nBlks):
					P[i + M*iblk,ifreq] = crealf(U[nBlks*i + iblk])
			# Store L
			for iblk in range(nBlks):
				L[ifreq,iblk] = S[iblk]*S[iblk]

	free(qf)
	free(Q)
	free(U)
	free(S)
	free(V)

	# Sort
	with cr_block('SPOD.sort'):
		_ssort(&L[0,0],&P[0,0],&f[0],M,nBlks,nf)

	return L, P, f

@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _drun(double[:,::1] X, double[:] t, int nDFT, int nolap, int remove_mean):
	'''
	Run SPOD analysis of a matrix X.

	Inputs:
		- X[ndims*nmesh,nt]: data matrix
		- dt:                timestep between adjacent snapshots
		- npwin:             number of points in each window (0 will set default value: ~10% nt)
		- nolap:             number of overlap points between windows (0 will set default value: 50% nwin)
		- remove_mean:       whether or not to remove the mean flow

	Returns:
		- L:  modal energy spectra.
		- P:  SPOD modes, whose spatial dimensions are identical to those of X.
		- f:  frequency vector.
	''' 
	cdef int i, iblk, ifreq, ip, i0, nBlks, nf, M = X.shape[0], N = X.shape[1], retval
	cdef double winWeight, dt = t[1] - t[0]

	cdef double *window
	cdef double *X_mean
	cdef double *Xf
	cdef double *Y
	cdef np.complex128_t *qk
	cdef np.complex128_t *Q
	cdef np.complex128_t *U
	cdef double *S
	cdef np.complex128_t *V

	# Output arrays
	cdef np.ndarray[np.double_t,ndim=2] L
	cdef np.ndarray[np.double_t,ndim=2] P
	cdef np.ndarray[np.double_t,ndim=1] f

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
			# Compute substract temporal mean
			c_dsubtract_mean(Y,&X[0,0],X_mean,M,N)
			free(X_mean)
	else:
		memcpy(Y,&X[0,0],M*N*sizeof(double))

	# Set frequency axis
	nf = <int>(ceil(nDFT/2)) + 1

	f = np.zeros((nf,)       ,dtype=np.double)
	L = np.zeros((nf,nBlks)  ,dtype=np.double)
	P = np.zeros((M*nBlks,nf),dtype=np.double)

	# Set frequency axis
	for i in range(nf):
		f[i] = <double>(i)/dt/<double>(nDFT)

	# Allocate memory
	Xf = <double*>malloc(nDFT*sizeof(double))
	qk = <np.complex128_t*>malloc(M*nf*sizeof(np.complex128_t))
	Q  = <np.complex128_t*>malloc(M*nf*nBlks*sizeof(np.complex128_t))
	with cr_block('SPOD.fft'):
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

	free(qk)
	free(window)
	free(Xf)

	# Allocate memory
	qf = <np.complex128_t*>malloc(M*nBlks*sizeof(np.complex128_t))
	U  = <np.complex128_t*>malloc(M*nBlks*sizeof(np.complex128_t))
	S  = <double*>malloc(nBlks*sizeof(double))
	V  = <np.complex128_t*>malloc(nBlks*nBlks*sizeof(np.complex128_t))

	with cr_block('SPOD.SVD'):
		for ifreq in range(nf):
			# Load block in qf
			for i in range(M):
				for iblk in range(nBlks):
					qf[nBlks*i + iblk] = Q[nf*nBlks*i + nBlks*ifreq + iblk]/sqrt(nBlks)
			# Run SVD
			retval = c_ztsqr_svd(U,S,V,qf,M,nBlks)
			if not retval == 0: raiseError('Problems computing SVD!')
			# Store P
			for i in range(M):
				for iblk in range(nBlks):
					P[i + M*iblk,ifreq] = creal(U[nBlks*i + iblk])
			# Store L
			for iblk in range(nBlks):
				L[ifreq,iblk] = S[iblk]*S[iblk]

	free(qf)
	free(Q)
	free(U)
	free(S)
	free(V)

	# Sort
	with cr_block('SPOD.sort'):
		_dsort(&L[0,0],&P[0,0],&f[0],M,nBlks,nf)

	return L, P, f

@cr('SPOD.run')
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def run(real[:,::1] X, real[:] t, int nDFT=0, int nolap=0, int remove_mean=True):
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

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Modal energy L (nf,nBlks), local rows of the real part of the modes P (M*nBlks,nf), with the M rows of block b in rows b*M to (b+1)*M - 1, and frequencies f (nf,).
	'''
	if real is double:
		return _drun(X,t,nDFT,nolap,remove_mean)
	else:
		return _srun(X,t,nDFT,nolap,remove_mean)