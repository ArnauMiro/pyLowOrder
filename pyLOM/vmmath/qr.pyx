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
from .cfuncs       cimport c_sqr, c_stsqr, c_srandomized_qr, c_slocal_randomized_qr, c_sinit_randomized_qr, c_supdate_randomized_qr
from .cfuncs       cimport c_dqr, c_dtsqr, c_drandomized_qr, c_dlocal_randomized_qr, c_dinit_randomized_qr, c_dupdate_randomized_qr
from .cfuncs       cimport c_cqr, c_ctsqr 
from .cfuncs       cimport c_zqr, c_ztsqr 
from ..utils.cr     import cr
from ..utils.errors import raiseError
from ..utils.mpi    import mpi_bcast


@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _sqr(float[:,::1] A):
	'''
	QR factorization using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	cdef int retval, m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] Q = np.zeros((m,n),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] R = np.zeros((n,n),dtype=np.float32)
	retval = c_sqr(&Q[0,0],&R[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing QR factorization!')
	return Q,R

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dqr(double[:,::1] A):
	'''
	QR factorization using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	cdef int retval, m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] Q = np.zeros((m,n),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] R = np.zeros((n,n),dtype=np.double)
	retval = c_dqr(&Q[0,0],&R[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing QR factorization!')
	return Q,R

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _cqr(np.complex64_t[:,::1] A):
	'''
	QR factorization using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	cdef int retval, m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] Q = np.zeros((m,n),dtype=np.complex64)
	cdef np.ndarray[np.complex64_t,ndim=2] R = np.zeros((n,n),dtype=np.complex64)
	retval = c_cqr(&Q[0,0],&R[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing QR factorization!')
	return Q,R

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zqr(np.complex128_t[:,::1] A):
	'''
	QR factorization using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	cdef int retval, m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] Q = np.zeros((m,n),dtype=np.complex128)
	cdef np.ndarray[np.complex128_t,ndim=2] R = np.zeros((n,n),dtype=np.complex128)
	retval = c_zqr(&Q[0,0],&R[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing QR factorization!')
	return Q,R

@cr('math.qr')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def qr(real_full[:,::1] A):
	'''
	QR factorization using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	if real_full is np.complex128_t:
		return _zqr(A)
	elif real_full is np.complex64_t:
		return _cqr(A)
	elif real_full is double:
		return _dqr(A)
	else:
		return _sqr(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _stsqr(float[:,::1] A):
	'''
	Parallel QR factorization using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] Qi = np.zeros((m,n),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] R  = np.zeros((n,n),dtype=np.float32)
	# Compute SVD using TSQR algorithm
	retval = c_stsqr(&Qi[0,0],&R[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing TSQR!')
	return Qi,R

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dtsqr(double[:,::1] A):
	'''
	Parallel QR factorization using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] Qi = np.zeros((m,n),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] R  = np.zeros((n,n),dtype=np.double)
	# Compute SVD using TSQR algorithm
	retval = c_dtsqr(&Qi[0,0],&R[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing TSQR!')
	return Qi,R

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _ctsqr(np.complex64_t[:,::1] A):
	'''
	Parallel QR factorization using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] Qi = np.zeros((m,n),dtype=np.complex64)
	cdef np.ndarray[np.complex64_t,ndim=2] R  = np.zeros((n,n),dtype=np.complex64)
	# Compute SVD using TSQR algorithm
	retval = c_ctsqr(&Qi[0,0],&R[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing TSQR!')
	return Qi,R

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _ztsqr(np.complex128_t[:,::1] A):
	'''
	Parallel QR factorization using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] Qi = np.zeros((m,n),dtype=np.complex128)
	cdef np.ndarray[np.complex128_t,ndim=2] R  = np.zeros((n,n),dtype=np.complex128)
	# Compute SVD using TSQR algorithm
	retval = c_ztsqr(&Qi[0,0],&R[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing TSQR!')
	return Qi,R

@cr('math.tsqr')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def tsqr(real_full[:,::1] A):
	'''
	Parallel QR factorization using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	if real_full is np.complex128_t:
		return _ztsqr(A)
	elif real_full is np.complex64_t:
		return _ctsqr(A)
	elif real_full is double:
		return _dtsqr(A)
	else:
		return _stsqr(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _slocal_randomized_qr(float[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)   
		B(r,n)  
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] Q = np.zeros((m,r),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] B = np.zeros((r,n),dtype=np.float32)
	# Compute SVD using randomized algorithm
	retval = c_slocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dlocal_randomized_qr(double[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)   
		B(n,n)    
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] Q = np.zeros((m,r),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] B = np.zeros((r,n),dtype=np.double)
	# Compute SVD using randomized algorithm
	retval = c_dlocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cr('math.randomized_qr')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def local_randomized_qr(real[:,::1] A, const int r, const int q, const int seed=-1):
	'''
	Parallel Single value decomposition (SVD) using Lapack.
		Q(m,r)   
		B(n,r)   
	'''
	# A local QR is independent on each rank, so it picks its own seed without a broadcast.
	seed = np.random.default_rng().integers(2**30) if seed < 0 else seed
	if real is double:
		return _dlocal_randomized_qr(A,r,q,seed)
	else:
		return _slocal_randomized_qr(A,r,q,seed)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _srandomized_qr(float[:,::1] A, int r, int q, int seed, bint local):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)   
		B(r,n)  
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] Q = np.zeros((m,r),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] B = np.zeros((r,n),dtype=np.float32)
	# Compute SVD using randomized algorithm
	retval = c_slocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed) if local else c_srandomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _drandomized_qr(double[:,::1] A, int r, int q, int seed, bint local):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)   
		B(n,n)    
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] Q = np.zeros((m,r),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] B = np.zeros((r,n),dtype=np.double)
	# Compute SVD using randomized algorithm
	retval = c_dlocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed) if local else c_drandomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cr('math.randomized_qr')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def randomized_qr(real[:,::1] A, const int r, const int q, const int seed=-1, const bint local=False, const bint hybrid=False):
	'''
	Parallel Single value decomposition (SVD) using Lapack.
		Q(m,r)   
		B(n,r)   
	'''
	# seed=-1 picks a random seed. Each rank holds some rows of A and the sketch is Y = A*Omega,
	# so every rank must draw the same Omega: rank 0 picks the seed and broadcasts it.
	# Seeds stay below 2**30 to leave room for the block offset of update_qr_streaming.
	# A local QR is independent on each rank, so it picks its own seed without a broadcast.
	if seed < 0:
		seed = np.random.default_rng().integers(2**30) if local else mpi_bcast(np.random.default_rng().integers(2**30))
	if real is double:
		return _drandomized_qr(A,r,q,seed,local)
	else:
		return _srandomized_qr(A,r,q,seed,local)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _sinit_qr_streaming(float[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)   
		B(r,n)  
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] Q = np.zeros((m,r),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] Y = np.zeros((m,r),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] B = np.zeros((r,n),dtype=np.float32)
	# Compute SVD using randomized algorithm
	retval = c_sinit_randomized_qr(&Q[0,0],&B[0,0],&Y[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B,Y

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dinit_qr_streaming(double[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)   
		B(n,n)    
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] Q = np.zeros((m,r),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] Y = np.zeros((m,r),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] B = np.zeros((r,n),dtype=np.double)
	# Compute SVD using randomized algorithm
	retval = c_dinit_randomized_qr(&Q[0,0],&B[0,0],&Y[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B,Y

@cr('math.init_qr_streaming')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def init_qr_streaming(real[:,::1] A, const int r, const int q, const int seed=-1):
	'''
	Parallel Single value decomposition (SVD) using Lapack.
		Q(m,r)   
		B(n,r)   
	'''
	# seed=-1 picks a random seed. Each rank holds some rows of A and the sketch is Y = A*Omega,
	# so every rank must draw the same Omega: rank 0 picks the seed and broadcasts it.
	# Seeds stay below 2**30 to leave room for the block offset of update_qr_streaming.
	seed = mpi_bcast(np.random.default_rng().integers(2**30)) if seed < 0 else seed
	if real is double:
		return _dinit_qr_streaming(A,r,q,seed)
	else:
		return _sinit_qr_streaming(A,r,q,seed)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _supdate_qr_streaming(float[:,::1] Q1, float[:,::1] B1, float[:,::1] Yo, float[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)   
		B(r,n)  
	'''
	cdef int retval
	cdef int m  = A.shape[0], n = A.shape[1], n1 = B1.shape[1]
	cdef int n2 = n1+n
	cdef np.ndarray[np.float32_t,ndim=2] Q2 = np.zeros((m,r), dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] B2 = np.zeros((r,n2),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] Yn = np.zeros((m,r), dtype=np.float32)
	# Compute SVD using randomized algorithm
	retval = c_supdate_randomized_qr(&Q2[0,0],&B2[0,0],&Yn[0,0],&Q1[0,0],&B1[0,0],&Yo[0,0],&A[0,0],m,n,n1,n2,r,q,seed)
	if not retval == 0: raiseError('Problems updating randomized QR!')
	return Q2,B2,Yn

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dupdate_qr_streaming(double[:,::1] Q1, double[:,::1] B1, double[:,::1] Yo, double[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)   
		B(r,n)  
	'''
	cdef int retval
	cdef int m  = A.shape[0], n = A.shape[1], n1 = B1.shape[1]
	cdef int n2 = n1+n
	cdef np.ndarray[np.double_t,ndim=2] Q2 = np.zeros((m,r), dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] B2 = np.zeros((r,n2),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] Yn = np.zeros((m,r), dtype=np.double)
	# Compute SVD using randomized algorithm
	retval = c_dupdate_randomized_qr(&Q2[0,0],&B2[0,0],&Yn[0,0],&Q1[0,0],&B1[0,0],&Yo[0,0],&A[0,0],m,n,n1,n2,r,q,seed)
	if not retval == 0: raiseError('Problems updating randomized QR!')
	return Q2,B2,Yn

@cr('math.qr_iteration')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def update_qr_streaming(real[:,::1] A, real[:,::1] Q1, real[:,::1] B1, real[:,::1] Yo, const int r, const int q, const int seed=-1):
	'''
	Parallel Single value decomposition (SVD) using Lapack.
		Q(m,r)   
		B(n,r)   
	'''
	# Each block needs its own Omega: with the same Omega, the accumulated sketch only sees the
	# sum of the blocks. A fixed seed is offset by the number of columns already processed, so the
	# same seed and blocks give the same result. seed=-1 picks a random seed on rank 0 and
	# broadcasts it, because every rank must draw the same Omega (see randomized_qr).
	cdef int bseed = mpi_bcast(np.random.default_rng().integers(2**30)) if seed < 0 else seed + B1.shape[1]
	if real is double:
		return _dupdate_qr_streaming(Q1,B1,Yo,A,r,q,bseed)
	else:
		return _supdate_qr_streaming(Q1,B1,Yo,A,r,q,bseed)