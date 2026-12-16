#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module.
#
# Last rev: 27/10/2021

cimport cython
cimport numpy as np

import numpy as np

from libc.stdlib   cimport malloc, free
from libc.string   cimport memcpy, memset
from .cfuncs       cimport real, real_complex, real_full
from .cfuncs       cimport c_ssvd, c_stsqr_svd, c_srandomized_qr, c_slocal_randomized_qr, c_sinit_randomized_qr, c_supdate_randomized_qr, c_srandomized_svd
from .cfuncs       cimport c_dsvd, c_dtsqr_svd, c_drandomized_qr, c_dlocal_randomized_qr, c_dinit_randomized_qr, c_dupdate_randomized_qr, c_drandomized_svd
from .cfuncs       cimport c_csvd, c_ctsqr_svd, c_crandomized_svd
from .cfuncs       cimport c_zsvd, c_ztsqr_svd, c_zrandomized_svd
from ..utils.cr     import cr
from ..utils.errors import raiseError
from ..utils.mpi    import mpi_bcast


@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _ssvd(float[:,::1] A, int do_copy):
	'''
	Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1], mn = min(m,n)
	cdef float *Y_copy
	cdef np.ndarray[np.float32_t,ndim=2] U = np.zeros((m,mn),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=1] S = np.zeros((mn,) ,dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] V = np.zeros((mn,n),dtype=np.float32)
	# Compute SVD
	if do_copy:
		Y_copy = <float*>malloc(m*n*sizeof(float))
		memcpy(Y_copy,&A[0,0],m*n*sizeof(float))
		retval = c_ssvd(&U[0,0],&S[0],&V[0,0],Y_copy,m,n)
		free(Y_copy)
	else:
		retval = c_ssvd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing SVD!')
	return U,S,V

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dsvd(double[:,::1] A, int do_copy):
	'''
	Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1], mn = min(m,n)
	cdef double *Y_copy
	cdef np.ndarray[np.double_t,ndim=2] U = np.zeros((m,mn),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=1] S = np.zeros((mn,) ,dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] V = np.zeros((mn,n),dtype=np.double)
	# Compute SVD
	if do_copy:
		Y_copy = <double*>malloc(m*n*sizeof(double))
		memcpy(Y_copy,&A[0,0],m*n*sizeof(double))
		retval = c_dsvd(&U[0,0],&S[0],&V[0,0],Y_copy,m,n)
		free(Y_copy)
	else:
		retval = c_dsvd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing SVD!')
	return U,S,V

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _csvd(np.complex64_t[:,::1] A, int do_copy):
	'''
	Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1], mn = min(m,n)
	cdef np.complex64_t *Y_copy
	cdef np.ndarray[np.complex64_t,ndim=2] U = np.zeros((m,mn),dtype=np.complex64)
	cdef np.ndarray[np.float32_t,ndim=1]   S = np.zeros((mn,) ,dtype=np.float32)
	cdef np.ndarray[np.complex64_t,ndim=2] V = np.zeros((mn,n),dtype=np.complex64)
	# Compute SVD
	if do_copy:
		Y_copy = <np.complex64_t*>malloc(m*n*sizeof(np.complex64_t))
		memcpy(Y_copy,&A[0,0],m*n*sizeof(np.complex64_t))
		retval = c_csvd(&U[0,0],&S[0],&V[0,0],Y_copy,m,n)
		free(Y_copy)
	else:
		retval = c_csvd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing SVD!')
	return U,S,V

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zsvd(np.complex128_t[:,::1] A, int do_copy):
	'''
	Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1], mn = min(m,n)
	cdef np.complex128_t *Y_copy
	cdef np.ndarray[np.complex128_t,ndim=2] U = np.zeros((m,mn),dtype=np.complex128)
	cdef np.ndarray[np.double_t,ndim=1]     S = np.zeros((mn,) ,dtype=np.double)
	cdef np.ndarray[np.complex128_t,ndim=2] V = np.zeros((mn,n),dtype=np.complex128)
	# Compute SVD
	if do_copy:
		Y_copy = <np.complex128_t*>malloc(m*n*sizeof(np.complex128_t))
		memcpy(Y_copy,&A[0,0],m*n*sizeof(np.complex128_t))
		retval = c_zsvd(&U[0,0],&S[0],&V[0,0],Y_copy,m,n)
		free(Y_copy)
	else:
		retval = c_zsvd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing SVD!')
	return U,S,V

@cr('math.svd')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def svd(real_full[:,::1] A, int do_copy=True):
	r'''
	Thin singular value decomposition A = U S VT.

	The signs follow svd_sign.

	Args:
		A (np.ndarray): Matrix A (M,N).
		do_copy (bool, optional): Whether to factorize a copy of A, so A is not overwritten (default: ``True``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Left singular vectors U (M,K), singular values S (K,) and right singular vectors VT (K,N), with K = min(M,N).
	'''
	if real_full is np.complex128_t:
		return _zsvd(A,do_copy)
	elif real_full is np.complex64_t:
		return _csvd(A,do_copy)
	elif real_full is double:
		return _dsvd(A,do_copy)	
	else:
		return _ssvd(A,do_copy)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _stsqr_svd(float[:,::1] A):
	'''
	Parallel Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] U = np.zeros((m,n),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=1] S = np.zeros((n,) ,dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] V = np.zeros((n,n),dtype=np.float32)
	# Compute SVD using TSQR algorithm
	retval = c_stsqr_svd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing TSQR SVD!')
	return U,S,V

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dtsqr_svd(double[:,::1] A):
	'''
	Parallel Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] U = np.zeros((m,n),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=1] S = np.zeros((n,) ,dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] V = np.zeros((n,n),dtype=np.double)
	# Compute SVD using TSQR algorithm
	retval = c_dtsqr_svd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing TSQR SVD!')
	return U,S,V

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _ctsqr_svd(np.complex64_t[:,::1] A):
	'''
	Parallel Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] U = np.zeros((m,n),dtype=np.complex64)
	cdef np.ndarray[np.float32_t,ndim=1]   S = np.zeros((n,) ,dtype=np.float32)
	cdef np.ndarray[np.complex64_t,ndim=2] V = np.zeros((n,n),dtype=np.complex64)
	# Compute SVD using TSQR algorithm
	retval = c_ctsqr_svd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing TSQR SVD!')
	return U,S,V

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _ztsqr_svd(np.complex128_t[:,::1] A):
	'''
	Parallel Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] U = np.zeros((m,n),dtype=np.complex128)
	cdef np.ndarray[np.double_t,ndim=1]     S = np.zeros((n,) ,dtype=np.double)
	cdef np.ndarray[np.complex128_t,ndim=2] V = np.zeros((n,n),dtype=np.complex128)
	# Compute SVD using TSQR algorithm
	retval = c_ztsqr_svd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing TSQR SVD!')
	return U,S,V

@cr('math.tsqr_svd')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def tsqr_svd(real_full[:,::1] Ai):
	r'''
	Parallel singular value decomposition of a tall and skinny matrix.

	The rows of A are distributed over the MPI ranks. A TSQR factorization
	(Demmel et al., 2012, doi: 10.1137/080731992) is followed by the SVD of R
	(Algorithm 2 of Sayadi and Schmid, 2016).

	Args:
		Ai (np.ndarray): Local rows of matrix A (Mi,N), with Mi >= N or Mi = 0 on every rank.

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Local rows of the left singular vectors U (Mi,N), singular values S (N,) and right singular vectors VT (N,N), the last two the same on every rank.
	'''
	if 0 < Ai.shape[0] < Ai.shape[1]: raiseError(f'TSQR needs at least as many rows as columns on each rank with rows, but this rank has {Ai.shape[0]} rows and {Ai.shape[1]} columns. Use svd instead, or fewer ranks.')
	if real_full is np.complex128_t:
		return _ztsqr_svd(Ai)
	elif real_full is np.complex64_t:
		return _ctsqr_svd(Ai)
	elif real_full is double:
		return _dtsqr_svd(Ai)
	else:
		return _stsqr_svd(Ai)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _srandomized_svd(float[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1], mn = min(m,n)
	cdef np.ndarray[np.float32_t,ndim=2] U = np.zeros((m,r),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=1] S = np.zeros((r,) ,dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] V = np.zeros((r,n),dtype=np.float32)
	# Compute SVD using randomized algorithm
	retval = c_srandomized_svd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return U,S,V

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _drandomized_svd(double[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1], mn = min(m,n)
	cdef np.ndarray[np.double_t,ndim=2] U = np.zeros((m,r),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=1] S = np.zeros((r,) ,dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] V = np.zeros((r,n),dtype=np.double)
	# Compute SVD using randomized algorithm
	retval = c_drandomized_svd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return U,S,V

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _crandomized_svd(np.complex64_t[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1], mn = min(m,n)
	cdef np.ndarray[np.complex64_t,ndim=2] U = np.zeros((m,r),dtype=np.complex64)
	cdef np.ndarray[np.float32_t,ndim=1] S = np.zeros((r,) ,dtype=np.float32)
	cdef np.ndarray[np.complex64_t,ndim=2] V = np.zeros((r,n),dtype=np.complex64)
	# Compute SVD using randomized algorithm
	retval = c_crandomized_svd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return U,S,V

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zrandomized_svd(np.complex128_t[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized Single value decomposition (SVD) using Lapack.
		U(m,n)   are the POD modes.
		S(n)     are the singular values.
		V(n,n)   are the right singular vectors.
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1], mn = min(m,n)
	cdef np.ndarray[np.complex128_t,ndim=2] U = np.zeros((m,r),dtype=np.complex128)
	cdef np.ndarray[np.double_t,ndim=1] S = np.zeros((r,) ,dtype=np.double)
	cdef np.ndarray[np.complex128_t,ndim=2] V = np.zeros((r,n),dtype=np.complex128)
	# Compute SVD using randomized algorithm
	retval = c_zrandomized_svd(&U[0,0],&S[0],&V[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return U,S,V

@cr('math.randomized_svd')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def randomized_svd(real_full[:,::1] Ai, const int r, const int q, const int seed=-1):
	r'''
	Parallel randomized singular value decomposition.

	A randomized QR factorization A ~ Q B is followed by the SVD of B.

	Args:
		Ai (np.ndarray): Local rows of matrix A (Mi,N), with Mi >= r or Mi = 0 on every rank.
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a negative value picks a random seed, drawn on rank 0 and broadcast (default: ``-1``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Local rows of the left singular vectors U (Mi,r), singular values S (r,) and right singular vectors VT (r,N).
	'''
	if 0 < Ai.shape[0] < r: raiseError(f'The randomized QR needs at least r rows on each rank with rows, but this rank has {Ai.shape[0]} rows and r = {r}. Use a smaller r, or fewer ranks.')
	# seed=-1 picks a random seed. Each rank holds some rows of A and the sketch is Y = A*Omega,
	# so every rank must draw the same Omega: rank 0 picks the seed and broadcasts it.
	# Seeds stay below 2**30 to leave room for the block offset of update_qr_streaming.
	seed = mpi_bcast(np.random.default_rng().integers(2**30)) if seed < 0 else seed
	if real_full is np.complex128_t:
		return _zrandomized_svd(Ai,r,q,seed)
	elif real_full is np.complex64_t:
		return _crandomized_svd(Ai,r,q,seed)
	elif real_full is double:
		return _drandomized_svd(Ai,r,q,seed)
	else:
		return _srandomized_svd(Ai,r,q,seed)