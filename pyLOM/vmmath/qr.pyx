#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module.
#
# Last rev: 18/12/2026

cimport cython
cimport numpy as np

import numpy as np

from libc.stdlib   cimport malloc, free
from libc.string   cimport memcpy, memset
from .cfuncs       cimport real, real_complex, real_full
<<<<<<< HEAD
from .cfuncs       cimport c_tsqr_inplace_nblocks
from .cfuncs       cimport c_sqr, c_stsqr, c_stsqr_inplace, c_srandomized_qr, c_slocal_randomized_qr, c_sinit_randomized_qr, c_supdate_randomized_qr
from .cfuncs       cimport c_dqr, c_dtsqr, c_dtsqr_inplace, c_drandomized_qr, c_dlocal_randomized_qr, c_dinit_randomized_qr, c_dupdate_randomized_qr
from .cfuncs       cimport c_cqr, c_ctsqr, c_ctsqr_inplace
from .cfuncs       cimport c_zqr, c_ztsqr, c_ztsqr_inplace
=======
from .cfuncs       cimport c_sqr, c_stsqr, c_srandomized_qr, c_slocal_randomized_qr, c_sinit_randomized_qr, c_supdate_randomized_qr
from .cfuncs       cimport c_dqr, c_dtsqr, c_drandomized_qr, c_dlocal_randomized_qr, c_dinit_randomized_qr, c_dupdate_randomized_qr
from .cfuncs       cimport c_cqr, c_ctsqr, c_crandomized_qr, c_clocal_randomized_qr, c_cinit_randomized_qr, c_cupdate_randomized_qr
from .cfuncs       cimport c_zqr, c_ztsqr, c_zrandomized_qr, c_zlocal_randomized_qr, c_zinit_randomized_qr, c_zupdate_randomized_qr
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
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
	r'''
	QR factorization with LAPACK.

	The signs are fixed so that the diagonal of R is non negative.

	Args:
		A (np.ndarray): Matrix A (M,N), with M >= N or M = 0.

	Returns:
		tuple[np.ndarray, np.ndarray]: Matrix Q (M,N) with orthonormal columns and upper triangular matrix R (N,N). An empty A (M = 0, e.g. the empty partition of a rank) gives an empty Q and a zero R.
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
def tsqr(real_full[:,::1] Ai):
	r'''
	Parallel tall and skinny QR factorization (Algorithm 1 of Demmel et al., 2012).

	The rows of A are distributed over the MPI ranks. Each rank factorizes its
	rows and the R factors are combined along a binary tree.

	A rank may hold no rows (an empty partition, such as the master rank of
	Alya). Its R is zero, and a rank that receives with a zero R keeps its
	partner's R instead of factorizing, so R and the rows of Q on the other
	ranks are the same as without the empty rank.

	Args:
		Ai (np.ndarray): Local rows of matrix A (Mi,N), with Mi >= N or Mi = 0 on every rank.

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of Q (Mi,N) and the matrix R (N,N), the same on every rank.
	'''
	if 0 < Ai.shape[0] < Ai.shape[1]: raiseError(f'TSQR needs at least as many rows as columns on each rank with rows, but this rank has {Ai.shape[0]} rows and {Ai.shape[1]} columns. Use svd instead, or fewer ranks.')
	if real_full is np.complex128_t:
		return _ztsqr(Ai)
	elif real_full is np.complex64_t:
		return _ctsqr(Ai)
	elif real_full is double:
		return _dtsqr(Ai)
	else:
		return _stsqr(Ai)

# Bytes of the row blocks that tsqr_inplace factorizes and multiplies one at a time
QR_INPLACE_BLOCK_BYTES = 2**27

def tsqr_inplace_blocks(int m, int n, int itemsize, int block_rows=0):
	r'''
	Row bounds of the blocks that tsqr_inplace works on, the same in the Python and the compiled versions.

	The m rows are split as evenly as possible into blocks of at least block_rows rows,
	and at least n rows. A single block holds all the rows when there are fewer than
	twice that many.

	Args:
		m (int): Number of local rows.
		n (int): Number of columns.
		itemsize (int): Bytes of an element.
		block_rows (int, optional): Rows of a block; 0 picks the rows of QR_INPLACE_BLOCK_BYTES (default: ``0``).

	Returns:
		np.ndarray: Bounds of the blocks (nblocks+1,), from 0 to m.
	'''
	cdef int nblocks = c_tsqr_inplace_nblocks(m,n,itemsize,block_rows)
	return np.array([(k*m)//nblocks for k in range(nblocks+1)],dtype=np.int64)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _stsqr_inplace(float[:,::1] A, int block_rows):
	'''
	Parallel QR factorization using Lapack, Q written over A
		R(n,n) is the R matrix
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] R = np.zeros((n,n),dtype=np.float32)
	retval = c_stsqr_inplace(&A[0,0],&R[0,0],m,n,block_rows)
	if not retval == 0: raiseError('Problems computing TSQR!')
	return R

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dtsqr_inplace(double[:,::1] A, int block_rows):
	'''
	Parallel QR factorization using Lapack, Q written over A
		R(n,n) is the R matrix
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] R = np.zeros((n,n),dtype=np.double)
	retval = c_dtsqr_inplace(&A[0,0],&R[0,0],m,n,block_rows)
	if not retval == 0: raiseError('Problems computing TSQR!')
	return R

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _ctsqr_inplace(np.complex64_t[:,::1] A, int block_rows):
	'''
	Parallel QR factorization using Lapack, Q written over A
		R(n,n) is the R matrix
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] R = np.zeros((n,n),dtype=np.complex64)
	retval = c_ctsqr_inplace(&A[0,0],&R[0,0],m,n,block_rows)
	if not retval == 0: raiseError('Problems computing TSQR!')
	return R

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _ztsqr_inplace(np.complex128_t[:,::1] A, int block_rows):
	'''
	Parallel QR factorization using Lapack, Q written over A
		R(n,n) is the R matrix
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] R = np.zeros((n,n),dtype=np.complex128)
	retval = c_ztsqr_inplace(&A[0,0],&R[0,0],m,n,block_rows)
	if not retval == 0: raiseError('Problems computing TSQR!')
	return R

@cr('math.tsqr_inplace')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def tsqr_inplace(real_full[:,::1] Ai, int block_rows=0):
	r'''
	Parallel tall and skinny QR factorization that writes Q over A.

	The factorization of tsqr (Algorithm 1 of Demmel et al., 2012, with the same
	reduction tree over the ranks, the same handling of empty partitions and the
	same signs), for matrices too large to keep A and Q at the same time. Each rank
	factorizes its rows in blocks (a sequential TSQR inside the rank: the QR of every
	block, then the QR of their stacked R) and writes Q over A, block by block, so
	besides A it needs about three blocks and some small matrices, where tsqr needs
	about four times A.

	With a single block on each rank (up to QR_INPLACE_BLOCK_BYTES of data, 128 MiB,
	or less than twice that) Q and R are bitwise those of tsqr. With several blocks
	the local factorization runs the same operations in another order, so Q and R
	match those of tsqr to rounding.

	Args:
		Ai (np.ndarray): Local rows of matrix A (Mi,N), C contiguous, with Mi >= N or Mi = 0 on every rank. Overwritten with Q.
		block_rows (int, optional): Rows of a block (at least N); 0 picks the rows of QR_INPLACE_BLOCK_BYTES (default: ``0``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of Q (Mi,N), stored in Ai, and the matrix R (N,N), the same on every rank.
	'''
	if 0 < Ai.shape[0] < Ai.shape[1]: raiseError(f'TSQR needs at least as many rows as columns on each rank with rows, but this rank has {Ai.shape[0]} rows and {Ai.shape[1]} columns. Use svd instead, or fewer ranks.')
	if real_full is np.complex128_t:
		R = _ztsqr_inplace(Ai,block_rows)
	elif real_full is np.complex64_t:
		R = _ctsqr_inplace(Ai,block_rows)
	elif real_full is double:
		R = _dtsqr_inplace(Ai,block_rows)
	else:
		R = _stsqr_inplace(Ai,block_rows)
	# Q is the memory of Ai: give back the array that was passed in
	Q = Ai.base if isinstance(Ai.base,np.ndarray) else np.asarray(Ai)
	return Q, R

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

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _clocal_randomized_qr(np.complex64_t[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)
		B(n,n)
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] Q = np.zeros((m,r),dtype=np.complex64)
	cdef np.ndarray[np.complex64_t,ndim=2] B = np.zeros((r,n),dtype=np.complex64)
	# Compute SVD using randomized algorithm
	retval = c_clocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zlocal_randomized_qr(np.complex128_t[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)
		B(n,n)
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] Q = np.zeros((m,r),dtype=np.complex128)
	cdef np.ndarray[np.complex128_t,ndim=2] B = np.zeros((r,n),dtype=np.complex128)
	# Compute SVD using randomized algorithm
	retval = c_zlocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cr('math.local_randomized_qr')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def local_randomized_qr(real_full[:,::1] A, const int r, const int q, const int seed=-1):
	r'''
	Randomized QR factorization A ~ Q B of the rows of each rank on their own, without the parallel TSQR.

	Args:
		A (np.ndarray): Local rows of the data matrix A (Mi,N), with Mi >= r or Mi = 0 on every rank.
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a negative value picks a random seed on each rank, without a broadcast (default: ``-1``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local basis Q (Mi,r) and projection B = Q^H A (r,N).
	'''
	if 0 < A.shape[0] < r: raiseError(f'The randomized QR needs at least r rows on each rank with rows, but this rank has {A.shape[0]} rows and r = {r}. Use a smaller r, or fewer ranks.')
	# A local QR is independent on each rank, so it picks its own seed without a broadcast.
	seed = np.random.default_rng().integers(2**30) if seed < 0 else seed
	if real_full is np.complex128_t:
		return _zlocal_randomized_qr(A,r,q,seed)
	elif real_full is np.complex64_t:
		return _clocal_randomized_qr(A,r,q,seed)
	elif real_full is double:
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

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _crandomized_qr(np.complex64_t[:,::1] A, int r, int q, int seed, bint local):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)
		B(n,n)
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] Q = np.zeros((m,r),dtype=np.complex64)
	cdef np.ndarray[np.complex64_t,ndim=2] B = np.zeros((r,n),dtype=np.complex64)
	# Compute SVD using randomized algorithm
	retval = c_clocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed) if local else c_crandomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zrandomized_qr(np.complex128_t[:,::1] A, int r, int q, int seed, bint local):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)
		B(n,n)
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] Q = np.zeros((m,r),dtype=np.complex128)
	cdef np.ndarray[np.complex128_t,ndim=2] B = np.zeros((r,n),dtype=np.complex128)
	# Compute SVD using randomized algorithm
	retval = c_zlocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed) if local else c_zrandomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cr('math.randomized_qr')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def randomized_qr(real_full[:,::1] Ai, const int r, const int q, const int seed=-1, const bint local=False, const bint hybrid=False):
	r'''
	Randomized QR factorization A ~ Q B.

	Args:
		Ai (np.ndarray): Local rows of the data matrix A (Mi,N), with Mi >= r or Mi = 0 on every rank.
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a negative value picks a random seed, drawn on rank 0 and broadcast so every rank uses the same sketch (default: ``-1``).
		local (bool, optional): Factorize the rows of each rank on their own, without the parallel TSQR (default: ``False``).
		hybrid (bool, optional): Compute the products on the CPU and the QR on the GPU. Not used in the compiled build, which has no GPU path (default: ``False``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of the basis Q (Mi,r) and projection B = Q^H A (r,N).
	'''
	if 0 < Ai.shape[0] < r: raiseError(f'The randomized QR needs at least r rows on each rank with rows, but this rank has {Ai.shape[0]} rows and r = {r}. Use a smaller r, or fewer ranks.')
	# seed=-1 picks a random seed. Each rank holds some rows of A and the sketch is Y = A*Omega,
	# so every rank must draw the same Omega: rank 0 picks the seed and broadcasts it.
	# Seeds stay below 2**30 to leave room for the block offset of update_qr_streaming.
	# A local QR is independent on each rank, so it picks its own seed without a broadcast.
	if seed < 0:
		seed = np.random.default_rng().integers(2**30) if local else mpi_bcast(np.random.default_rng().integers(2**30))
	if real_full is np.complex128_t:
		return _zrandomized_qr(Ai,r,q,seed,local)
	elif real_full is np.complex64_t:
		return _crandomized_qr(Ai,r,q,seed,local)
	elif real_full is double:
		return _drandomized_qr(Ai,r,q,seed,local)
	else:
		return _srandomized_qr(Ai,r,q,seed,local)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _sinit_qr_streaming(float[:,::1] A, int r, int q, int seed, bint local):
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
	retval = c_slocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed) if local else c_sinit_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dinit_qr_streaming(double[:,::1] A, int r, int q, int seed, bint local):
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
	retval = c_dlocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed) if local else c_dinit_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _cinit_qr_streaming(np.complex64_t[:,::1] A, int r, int q, int seed, bint local):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)
		B(n,n)
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] Q = np.zeros((m,r),dtype=np.complex64)
	cdef np.ndarray[np.complex64_t,ndim=2] B = np.zeros((r,n),dtype=np.complex64)
	# Compute SVD using randomized algorithm
	retval = c_clocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed) if local else c_cinit_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zinit_qr_streaming(np.complex128_t[:,::1] A, int r, int q, int seed, bint local):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)
		B(n,n)
	'''
	cdef int retval
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] Q = np.zeros((m,r),dtype=np.complex128)
	cdef np.ndarray[np.complex128_t,ndim=2] B = np.zeros((r,n),dtype=np.complex128)
	# Compute SVD using randomized algorithm
	retval = c_zlocal_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed) if local else c_zinit_randomized_qr(&Q[0,0],&B[0,0],&A[0,0],m,n,r,q,seed)
	if not retval == 0: raiseError('Problems computing Randomized SVD!')
	return Q,B

@cr('math.init_qr_streaming')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def init_qr_streaming(real_full[:,::1] Ai, const int r, const int q, const int seed=-1, const bint local=False, const bint hybrid=False):
	r'''
	First step of a streaming randomized QR factorization.

	Factorizes the first block of data; the next blocks are added with
	update_qr_streaming.

	Args:
		Ai (np.ndarray): Local rows of the first block of data (Mi,N), with Mi >= r or Mi = 0 on every rank.
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a negative value picks a random seed, drawn on rank 0 and broadcast so every rank uses the same sketch (default: ``-1``).
		local (bool, optional): Factorize the rows of each rank on their own, without the parallel TSQR (default: ``False``).
		hybrid (bool, optional): Compute the products on the CPU and the QR on the GPU. Not used in the compiled build, which has no GPU path (default: ``False``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of the basis Q (Mi,r) and projection B = Q^H A (r,N).
	'''
	if 0 < Ai.shape[0] < r: raiseError(f'The randomized QR needs at least r rows on each rank with rows, but this rank has {Ai.shape[0]} rows and r = {r}. Use a smaller r, or fewer ranks.')
	# seed=-1 picks a random seed. Each rank holds some rows of A and the sketch is Y = A*Omega,
	# so every rank must draw the same Omega: rank 0 picks the seed and broadcasts it.
	# Seeds stay below 2**30 to leave room for the block offset of update_qr_streaming.
	# A local QR is independent on each rank, so it picks its own seed without a broadcast.
	if seed < 0:
		seed = np.random.default_rng().integers(2**30) if local else mpi_bcast(np.random.default_rng().integers(2**30))
	if real_full is np.complex128_t:
		return _zinit_qr_streaming(Ai,r,q,seed,local)
	elif real_full is np.complex64_t:
		return _cinit_qr_streaming(Ai,r,q,seed,local)
	elif real_full is double:
		return _dinit_qr_streaming(Ai,r,q,seed,local)
	else:
		return _sinit_qr_streaming(Ai,r,q,seed,local)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _supdate_qr_streaming(float[:,::1] Q1, float[:,::1] B1, float[:,::1] A, int r, int q, int seed):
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
	# Compute SVD using randomized algorithm
	retval = c_supdate_randomized_qr(&Q2[0,0],&B2[0,0],&Q1[0,0],&B1[0,0],&A[0,0],m,n,n1,n2,r,q,seed)
	if not retval == 0: raiseError('Problems updating randomized QR!')
	return Q2,B2

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dupdate_qr_streaming(double[:,::1] Q1, double[:,::1] B1, double[:,::1] A, int r, int q, int seed):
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
	# Compute SVD using randomized algorithm
	retval = c_dupdate_randomized_qr(&Q2[0,0],&B2[0,0],&Q1[0,0],&B1[0,0],&A[0,0],m,n,n1,n2,r,q,seed)
	if not retval == 0: raiseError('Problems updating randomized QR!')
	return Q2,B2

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _cupdate_qr_streaming(np.complex64_t[:,::1] Q1, np.complex64_t[:,::1] B1, np.complex64_t[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)
		B(r,n)
	'''
	cdef int retval
	cdef int m  = A.shape[0], n = A.shape[1], n1 = B1.shape[1]
	cdef int n2 = n1+n
	cdef np.ndarray[np.complex64_t,ndim=2] Q2 = np.zeros((m,r), dtype=np.complex64)
	cdef np.ndarray[np.complex64_t,ndim=2] B2 = np.zeros((r,n2),dtype=np.complex64)
	# Compute SVD using randomized algorithm
	retval = c_cupdate_randomized_qr(&Q2[0,0],&B2[0,0],&Q1[0,0],&B1[0,0],&A[0,0],m,n,n1,n2,r,q,seed)
	if not retval == 0: raiseError('Problems updating randomized QR!')
	return Q2,B2

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zupdate_qr_streaming(np.complex128_t[:,::1] Q1, np.complex128_t[:,::1] B1, np.complex128_t[:,::1] A, int r, int q, int seed):
	'''
	Parallel Randomized QR factorization using Lapack.
		Q(m,r)
		B(r,n)
	'''
	cdef int retval
	cdef int m  = A.shape[0], n = A.shape[1], n1 = B1.shape[1]
	cdef int n2 = n1+n
	cdef np.ndarray[np.complex128_t,ndim=2] Q2 = np.zeros((m,r), dtype=np.complex128)
	cdef np.ndarray[np.complex128_t,ndim=2] B2 = np.zeros((r,n2),dtype=np.complex128)
	# Compute SVD using randomized algorithm
	retval = c_zupdate_randomized_qr(&Q2[0,0],&B2[0,0],&Q1[0,0],&B1[0,0],&A[0,0],m,n,n1,n2,r,q,seed)
	if not retval == 0: raiseError('Problems updating randomized QR!')
	return Q2,B2

@cr('math.qr_iteration')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def update_qr_streaming(real_full[:,::1] Ai, real_full[:,::1] Q1, real_full[:,::1] B1, const int r, const int q, const int seed=-1):
	r'''
	Add a new block of data to a streaming randomized QR factorization.

	The data seen so far is only known through its factorization Q1 B1, so the
	sketch and the power iterations work with A = [Q1 B1 | Ai].

	Args:
		Ai (np.ndarray): Local rows of the new block of data (Mi,N), with Mi >= r or Mi = 0 on every rank.
		Q1 (np.ndarray): Local rows of the current basis (Mi,r).
		B1 (np.ndarray): Current projection of the data seen so far (r,N1).
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a fixed seed is offset by N1, so the same seed and blocks give the same result, and a negative value picks a random seed on rank 0 and broadcasts it (default: ``-1``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of the new basis Q2 (Mi,r) and projection of all the data B2 (r,N1+N).
	'''
	if 0 < Ai.shape[0] < r: raiseError(f'The randomized QR needs at least r rows on each rank with rows, but this rank has {Ai.shape[0]} rows and r = {r}. Use a smaller r, or fewer ranks.')
	# Each block needs its own Omega: with the same Omega, the accumulated sketch only sees the
	# sum of the blocks. A fixed seed is offset by the number of columns already processed, so the
	# same seed and blocks give the same result. seed=-1 picks a random seed on rank 0 and
	# broadcasts it, because every rank must draw the same Omega (see randomized_qr).
	# The power iterations use the old data through Q1*B1 (see update_randomized_qr in qr.c).
	cdef int bseed = mpi_bcast(np.random.default_rng().integers(2**30)) if seed < 0 else seed + B1.shape[1]
	if real_full is np.complex128_t:
		return _zupdate_qr_streaming(Q1,B1,Ai,r,q,bseed)
	elif real_full is np.complex64_t:
		return _cupdate_qr_streaming(Q1,B1,Ai,r,q,bseed)
	elif real_full is double:
		return _dupdate_qr_streaming(Q1,B1,Ai,r,q,bseed)
	else:
		return _supdate_qr_streaming(Q1,B1,Ai,r,q,bseed)