#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - vector/matrix math.
#
# Last rev: 27/10/2021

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
from libc.stdlib   cimport malloc, free
from libc.string   cimport memcpy, memset
from libc.math     cimport sqrt, atan2
from .cfuncs       cimport real, real_complex, real_full
from .cfuncs       cimport c_stranspose, c_svector_sum, c_svector_norm, c_svector_mean, c_svector_abs, c_smatmul, c_smatmulp, c_svecmat, c_svecmatT, c_sinv, c_scholesky, c_ssort, c_sargsort, c_sflip, c_sdiag, c_sdiag2
from .cfuncs       cimport c_dtranspose, c_dvector_sum, c_dvector_norm, c_dvector_mean, c_dvector_abs, c_dmatmul, c_dmatmulp, c_dvecmat, c_dvecmatT, c_dinv, c_dcholesky, c_dsort, c_dargsort, c_dflip, c_ddiag, c_ddiag2
from .cfuncs       cimport c_ctranspose, c_cvector_sum, c_cvector_norm, c_cvector_mean, c_cmatmul, c_cmatmulp, c_cvecmat, c_cvecmatT, c_cvector_abs, c_cinv, c_ceigen, c_ceigen_cplx, c_ccholesky, c_cvandermonde, c_cvandermonde_time, c_csort, c_cargsort, c_cflip, c_cconj, c_cdagger, c_cdiag, c_cdiag2
from .cfuncs       cimport c_ztranspose, c_zvector_sum, c_zvector_norm, c_zvector_mean, c_zmatmul, c_zmatmulp, c_zvecmat, c_zvecmatT, c_zvector_abs, c_zinv, c_zeigen, c_zeigen_cplx, c_zcholesky, c_zvandermonde, c_zvandermonde_time, c_zsort, c_zargsort, c_zflip, c_zconj, c_zdagger, c_zdiag, c_zdiag2

from ..utils.cr     import cr
from ..utils.errors import raiseError

ctypedef fused complexM:
	np.complex64_t[::1]
	np.complex128_t[::1]
	np.complex64_t[:,::1]
	np.complex128_t[:,::1]
ctypedef fused fullM:
	float[::1]
	double[::1]
	np.complex64_t[::1]
	np.complex128_t[::1]
	float[:,::1]
	double[:,::1]
	np.complex64_t[:,::1]
	np.complex128_t[:,::1]


## Cython functions
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=2] _stranspose(float[:,::1] A):
	'''
	Transposed of matrix A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] At = np.zeros((n,m),dtype=np.float32)
	c_stranspose(&A[0,0], &At[0,0], m,n)
	return At

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=2] _dtranspose(double[:,::1] A):
	'''
	Transposed of matrix A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] At = np.zeros((n,m),dtype=np.double)
	c_dtranspose(&A[0,0], &At[0,0], m,n)
	return At

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _ctranspose(np.complex64_t[:,::1] A):
	'''
	Transposed of matrix A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] At = np.zeros((n,m),dtype=np.complex64)
	c_ctranspose(&A[0,0], &At[0,0], m,n)
	return At

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _ztranspose(np.complex128_t[:,::1] A):
	'''
	Transposed of matrix A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] At = np.zeros((n,m),dtype=np.complex128)
	c_ztranspose(&A[0,0], &At[0,0], m,n)
	return At

@cr('math.transpose')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def transpose(real_full[:,::1] A):
	r'''
	Transpose of a matrix.

	Args:
		A (np.ndarray): Matrix A (M,N).

	Returns:
		np.ndarray: Transposed matrix (N,M).
	'''
	if real_full is np.complex128_t:
		return _ztranspose(A)
	elif real_full is np.complex64_t:
		return _ctranspose(A)
	elif real_full is double:
		return _dtranspose(A)
	else:
		return _stranspose(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef float _svector_sum(float[::1] v, int start=0):
	'''
	Sum of a vector
	'''
	cdef int n = v.shape[0]
	cdef float norm = 0.
	norm = c_svector_sum(&v[0],start,n)
	return norm

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef double _dvector_sum(double[::1] v, int start=0):
	'''
	Sum of a vector
	'''
	cdef int n = v.shape[0]
	cdef double norm = 0.
	norm = c_dvector_sum(&v[0],start,n)
	return norm

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.complex64_t _cvector_sum(np.complex64_t[::1] v, int start=0):
	'''
	Sum of a complex vector
	'''
	cdef int n = v.shape[0]
	return c_cvector_sum(&v[0],start,n)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.complex128_t _zvector_sum(np.complex128_t[::1] v, int start=0):
	'''
	Sum of a complex vector
	'''
	cdef int n = v.shape[0]
	return c_zvector_sum(&v[0],start,n)

@cr('math.vector_sum')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def vector_sum(real_full[::1] v, int start=0):
	r'''
	Sum of the entries of a vector.

	Args:
		v (np.ndarray): Vector (N,), real or complex.
		start (int, optional): First position of the vector that is summed (default: ``0``).

	Returns:
		float or complex: Sum of v[start:], complex for a complex vector.
	'''
	if real_full is np.complex128_t:
		return _zvector_sum(v,start)
	elif real_full is np.complex64_t:
		return _cvector_sum(v,start)
	elif real_full is double:
		return _dvector_sum(v,start)
	else:
		return _svector_sum(v,start)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef float _svector_norm(float[::1] v, int start=0):
	'''
	L2 norm of a vector
	'''
	cdef int n = v.shape[0]
	cdef float norm = 0.
	norm = c_svector_norm(&v[0],start,n)
	return norm

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef double _dvector_norm(double[::1] v, int start=0):
	'''
	L2 norm of a vector
	'''
	cdef int n = v.shape[0]
	cdef double norm = 0.
	norm = c_dvector_norm(&v[0],start,n)
	return norm

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef float _cvector_norm(np.complex64_t[::1] v, int start=0):
	'''
	Norm of a complex vector
	'''
	cdef int n = v.shape[0]
	return c_cvector_norm(&v[0],start,n)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef double _zvector_norm(np.complex128_t[::1] v, int start=0):
	'''
	Norm of a complex vector
	'''
	cdef int n = v.shape[0]
	return c_zvector_norm(&v[0],start,n)

@cr('math.vector_norm')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def vector_norm(real_full[::1] v, int start=0):
	r'''
	L2 norm of a vector.

	Args:
		v (np.ndarray): Vector (N,), real or complex.
		start (int, optional): First position of the vector included in the norm (default: ``0``).

	Returns:
		float: L2 norm of v[start:].
	'''
	if real_full is np.complex128_t:
		return _zvector_norm(v,start)
	elif real_full is np.complex64_t:
		return _cvector_norm(v,start)
	elif real_full is double:
		return _dvector_norm(v,start)
	else:
		return _svector_norm(v,start)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef float _svector_mean(float[::1] v, int start=0):
	'''
	Sum of a vector
	'''
	cdef int n = v.shape[0]
	cdef float norm = 0.
	norm = c_svector_mean(&v[0],start,n)
	return norm

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef double _dvector_mean(double[::1] v, int start=0):
	'''
	Sum of a vector
	'''
	cdef int n = v.shape[0]
	cdef double norm = 0.
	norm = c_dvector_mean(&v[0],start,n)
	return norm

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.complex64_t _cvector_mean(np.complex64_t[::1] v, int start=0):
	'''
	Mean of a complex vector
	'''
	cdef int n = v.shape[0]
	return c_cvector_mean(&v[0],start,n)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.complex128_t _zvector_mean(np.complex128_t[::1] v, int start=0):
	'''
	Mean of a complex vector
	'''
	cdef int n = v.shape[0]
	return c_zvector_mean(&v[0],start,n)

@cr('math.vector_mean')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def vector_mean(real_full[::1] v, int start=0):
	r'''
	Mean of the entries of a vector.

	Args:
		v (np.ndarray): Vector (N,), real or complex.
		start (int, optional): First position of the vector included in the mean (default: ``0``).

	Returns:
		float or complex: Mean of v[start:], complex for a complex vector.
	'''
	if real_full is np.complex128_t:
		return _zvector_mean(v,start)
	elif real_full is np.complex64_t:
		return _cvector_mean(v,start)
	elif real_full is double:
		return _dvector_mean(v,start)
	else:
		return _svector_mean(v,start)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=2] _smatmul(float[:,::1] A, float[:,::1] B):
	'''
	Matrix multiplication C = A x B
	'''
	cdef int m = A.shape[0], k = A.shape[1], n = B.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] C = np.zeros((m,n),dtype=np.float32)
	c_smatmul(&C[0,0],&A[0,0],&B[0,0],m,n,k)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=2] _dmatmul(double[:,::1] A, double[:,::1] B):
	'''
	Matrix multiplication C = A x B
	'''
	cdef int m = A.shape[0], k = A.shape[1], n = B.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] C = np.zeros((m,n),dtype=np.double)
	c_dmatmul(&C[0,0],&A[0,0],&B[0,0],m,n,k)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cmatmul(np.complex64_t[:,::1] A, np.complex64_t[:,::1] B):
	'''
	Matrix multiplication C = A x B
	'''
	cdef int m = A.shape[0], k = A.shape[1], n = B.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] C = np.zeros((m,n),dtype=np.complex64)
	c_cmatmul(&C[0,0],&A[0,0],&B[0,0],m,n,k)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zmatmul(np.complex128_t[:,::1] A, np.complex128_t[:,::1] B):
	'''
	Matrix multiplication C = A x B
	'''
	cdef int m = A.shape[0], k = A.shape[1], n = B.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] C = np.zeros((m,n),dtype=np.complex128)
	c_zmatmul(&C[0,0],&A[0,0],&B[0,0],m,n,k)
	return C

@cr('math.matmul')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def matmul(real_full[:,::1] A, real_full[:,::1] B):
	r'''
	Matrix product C = A B.

	Args:
		A (np.ndarray): Matrix A (M,Q).
		B (np.ndarray): Matrix B (Q,N).

	Returns:
		np.ndarray: Matrix C (M,N).
	'''
	# The inner sizes must agree: the C routine reads B with the columns of A
	if A.shape[1] != B.shape[0]:
		raiseError(f'Matrix <A> is {A.shape[0]}x{A.shape[1]} and <B> is {B.shape[0]}x{B.shape[1]}: the inner sizes differ')
	# Select type
	if real_full is np.complex128_t:
		return _zmatmul(A,B)
	elif real_full is np.complex64_t:
		return _cmatmul(A,B)
	elif real_full is double:
		return _dmatmul(A,B)
	else:
		return _smatmul(A,B)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=2] _smatmulp(float[:,::1] A, float[:,::1] B):
	'''
	Matrix multiplication C = A x B
	'''
	cdef int m = A.shape[0], k = A.shape[1], n = B.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] C = np.zeros((m,n),dtype=np.float32)
	c_smatmulp(&C[0,0],&A[0,0],&B[0,0],m,n,k)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=2] _dmatmulp(double[:,::1] A, double[:,::1] B):
	'''
	Matrix multiplication C = A x B
	'''
	cdef int m = A.shape[0], k = A.shape[1], n = B.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] C = np.zeros((m,n),dtype=np.double)
	c_dmatmulp(&C[0,0],&A[0,0],&B[0,0],m,n,k)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cmatmulp(np.complex64_t[:,::1] A, np.complex64_t[:,::1] B):
	'''
	Matrix multiplication C = A x B
	'''
	cdef int m = A.shape[0], k = A.shape[1], n = B.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] C = np.zeros((m,n),dtype=np.complex64)
	c_cmatmulp(&C[0,0],&A[0,0],&B[0,0],m,n,k)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zmatmulp(np.complex128_t[:,::1] A, np.complex128_t[:,::1] B):
	'''
	Matrix multiplication C = A x B
	'''
	cdef int m = A.shape[0], k = A.shape[1], n = B.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] C = np.zeros((m,n),dtype=np.complex128)
	c_zmatmulp(&C[0,0],&A[0,0],&B[0,0],m,n,k)
	return C

@cr('math.matmulp')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def matmulp(real_full[:,::1] A, real_full[:,::1] B):
	r'''
	Matrix product C = A B of two matrices distributed over the MPI ranks.

	Each rank holds some columns of A and the matching rows of B; the partial
	products are summed over the ranks, so every rank gets the whole C.

	Args:
		A (np.ndarray): Local columns of matrix A (M,Q).
		B (np.ndarray): Local rows of matrix B (Q,N).

	Returns:
		np.ndarray: Matrix C (M,N), the same on every rank.
	'''
	# The inner sizes must agree: the C routine reads B with the columns of A
	if A.shape[1] != B.shape[0]:
		raiseError(f'Matrix <A> is {A.shape[0]}x{A.shape[1]} and <B> is {B.shape[0]}x{B.shape[1]}: the inner sizes differ')
	if real_full is np.complex128_t:
		return _zmatmulp(A,B)
	elif real_full is np.complex64_t:
		return _cmatmulp(A,B)
	elif real_full is double:
		return _dmatmulp(A,B)
	else:
		return _smatmulp(A,B)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=2] _svecmat(float[::1] v, float[:,::1] A):
	'''
	Vector times a matrix C = v x A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] C = np.zeros((m,n),dtype=np.float32)
	memcpy(&C[0,0],&A[0,0],m*n*sizeof(float))
	c_svecmat(&v[0],&C[0,0],m,n)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=2] _dvecmat(double[::1] v, double[:,::1] A):
	'''
	Vector times a matrix C = v x A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] C = np.zeros((m,n),dtype=np.double)
	memcpy(&C[0,0],&A[0,0],m*n*sizeof(double))
	c_dvecmat(&v[0],&C[0,0],m,n)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cvecmat(np.complex64_t[::1] v, np.complex64_t[:,::1] A):
	'''
	Vector times a matrix C = v x A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] C = np.zeros((m,n),dtype=np.complex64)
	memcpy(&C[0,0],&A[0,0],m*n*sizeof(np.complex64_t))
	c_cvecmat(&v[0],&C[0,0],m,n)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zvecmat(np.complex128_t[::1] v, np.complex128_t[:,::1] A):
	'''
	Vector times a matrix C = v x A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] C = np.zeros((m,n),dtype=np.complex128)
	memcpy(&C[0,0],&A[0,0],m*n*sizeof(np.complex128_t))
	c_zvecmat(&v[0],&C[0,0],m,n)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=2] _svecmatT(float[::1] v, float[:,::1] A):
	'''
	Vector times a matrix C = v x A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] C = np.zeros((m,n),dtype=np.float32)
	memcpy(&C[0,0],&A[0,0],m*n*sizeof(float))
	c_svecmatT(&v[0],&C[0,0],m,n)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=2] _dvecmatT(double[::1] v, double[:,::1] A):
	'''
	Vector times a matrix C = v x A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] C = np.zeros((m,n),dtype=np.double)
	memcpy(&C[0,0],&A[0,0],m*n*sizeof(double))
	c_dvecmatT(&v[0],&C[0,0],m,n)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cvecmatT(np.complex64_t[::1] v, np.complex64_t[:,::1] A):
	'''
	Vector times a matrix C = v x A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] C = np.zeros((m,n),dtype=np.complex64)
	memcpy(&C[0,0],&A[0,0],m*n*sizeof(np.complex64_t))
	c_cvecmatT(&v[0],&C[0,0],m,n)
	return C

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zvecmatT(np.complex128_t[::1] v, np.complex128_t[:,::1] A):
	'''
	Vector times a matrix C = v x A
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] C = np.zeros((m,n),dtype=np.complex128)
	memcpy(&C[0,0],&A[0,0],m*n*sizeof(np.complex128_t))
	c_zvecmatT(&v[0],&C[0,0],m,n)
	return C

@cr('math.vecmat')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def vecmat(real_full[::1] v, real_full[:,::1] A, transposed=False):
	r'''
	Product of a diagonal matrix, given by a vector, and a matrix.

	Computes C = diag(v) A, which scales row i of A by v[i], or, when
	transposed is True, C = A diag(v), which scales column i of A by v[i].

	Args:
		v (np.ndarray): Vector v (M,) or (N,) when transposed.
		A (np.ndarray): Matrix A (M,N).
		transposed (bool, optional): Scale the columns of A instead of its rows (default: ``False``).

	Returns:
		np.ndarray: Matrix C (M,N).
	'''
	if real_full is np.complex128_t:
		return _zvecmat(v,A) if not transposed else _zvecmatT(v,A)
	elif real_full is np.complex64_t:
		return _cvecmat(v,A) if not transposed else _cvecmatT(v,A)
	elif real_full is double:
		return _dvecmat(v,A) if not transposed else _dvecmatT(v,A)
	else:
		return _svecmat(v,A) if not transposed else _svecmatT(v,A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _sargsort(float[::1] v, int[::1] index):
	'''
	Indices that sort a vector, ties in their original order
	'''
	cdef int n = v.shape[0]
	c_sargsort(&v[0],&index[0],n)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _dargsort(double[::1] v, int[::1] index):
	'''
	Indices that sort a vector, ties in their original order
	'''
	cdef int n = v.shape[0]
	c_dargsort(&v[0],&index[0],n)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _cargsort(np.complex64_t[::1] v, int[::1] index):
	'''
	Indices that sort a vector, ties in their original order
	'''
	cdef int n = v.shape[0]
	c_cargsort(&v[0],&index[0],n)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef void _zargsort(np.complex128_t[::1] v, int[::1] index):
	'''
	Indices that sort a vector, ties in their original order
	'''
	cdef int n = v.shape[0]
	c_zargsort(&v[0],&index[0],n)

@cr('math.argsort')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def argsort(real_full[::1] v):
	r'''
	Indices that sort a vector in ascending order.

	The sort is stable: equal values keep their order. Complex values are sorted
	by their real part and then by their imaginary part.

	Args:
		v (np.ndarray): Vector v (N,).

	Returns:
		np.ndarray: Indices that sort v (N,).
	'''
	cdef int n = v.shape[0]
	cdef np.ndarray[np.int32_t,ndim=1] index = np.zeros((n,),dtype=np.int32)
	if real_full is np.complex128_t:
		_zargsort(v,index)
	elif real_full is np.complex64_t:
		_cargsort(v,index)
	elif real_full is double:
		_dargsort(v,index)
	else:
		_sargsort(v,index)
	return index.astype(np.int64) # as numpy and the Python version

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _ceigen(float[:,::1] A):
	'''
	Eigenvalues and eigenvectors using Lapack.
		real(n)   are the real eigenvalues.
		imag(n)   are the imaginary eigenvalues.
		vecs(n,n) are the right eigenvectors.
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.float32_t,ndim=1]   real = np.zeros((n,),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=1]   imag = np.zeros((n,),dtype=np.float32)
	cdef np.ndarray[np.complex64_t,ndim=2] vecs = np.zeros((n,n),dtype=np.complex64)
	# Compute eigenvalues and eigenvectors
	# LAPACK overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_ceigen(&real[0],&imag[0],&vecs[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing eigenvalues!')
	return real,imag,vecs

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zeigen(double[:,::1] A):
	'''
	Eigenvalues and eigenvectors using Lapack.
		real(n)   are the real eigenvalues.
		imag(n)   are the imaginary eigenvalues.
		vecs(n,n) are the right eigenvectors.
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.double_t,ndim=1] real = np.zeros((n,),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=1] imag = np.zeros((n,),dtype=np.double)
	cdef np.ndarray[np.complex128_t,ndim=2] vecs = np.zeros((n,n),dtype=np.complex128)
	# Compute eigenvalues and eigenvectors
	# LAPACK overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_zeigen(&real[0],&imag[0],&vecs[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing eigenvalues!')
	return real,imag,vecs

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _ceigen_cplx(np.complex64_t[:,::1] A):
	'''
	Eigenvalues and eigenvectors of a complex matrix using Lapack.
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.float32_t,ndim=1]   real = np.zeros((n,),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=1]   imag = np.zeros((n,),dtype=np.float32)
	cdef np.ndarray[np.complex64_t,ndim=2] vecs = np.zeros((n,n),dtype=np.complex64)
	# LAPACK overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_ceigen_cplx(&real[0],&imag[0],&vecs[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing eigenvalues!')
	return real,imag,vecs

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zeigen_cplx(np.complex128_t[:,::1] A):
	'''
	Eigenvalues and eigenvectors of a complex matrix using Lapack.
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.double_t,ndim=1]     real = np.zeros((n,),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=1]     imag = np.zeros((n,),dtype=np.double)
	cdef np.ndarray[np.complex128_t,ndim=2] vecs = np.zeros((n,n),dtype=np.complex128)
	# LAPACK overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_zeigen_cplx(&real[0],&imag[0],&vecs[0,0],&A[0,0],m,n)
	if not retval == 0: raiseError('Problems computing eigenvalues!')
	return real,imag,vecs

@cr('math.eigen')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def eigen(real_full[:,::1] A):
	r'''
	Eigenvalues and right eigenvectors of a square matrix.

	The entry of largest magnitude of each eigenvector is made real and positive,
	so the result does not depend on the LAPACK build. The eigenvectors of a
	conjugate pair of eigenvalues stay conjugate.

	.. warning::
		The computation always runs on the CPU, also for GPU arrays, until cupy
		implements linalg.eig.

	Args:
		A (np.ndarray): Matrix A (M,M), real or complex.

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Real part of the eigenvalues (M,), imaginary part of the eigenvalues (M,) and right eigenvectors (M,M), one per column.
	'''
	if real_full is np.complex128_t:
		return _zeigen_cplx(A)
	elif real_full is np.complex64_t:
		return _ceigen_cplx(A)
	elif real_full is double:
		return _zeigen(A)
	else:
		return _ceigen(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _spolar(float[:] rreal, float[:] iimag):
	'''
	Present a complex number in its polar form given its real and imaginary part
	'''
	cdef int i, n = rreal.shape[0]
	cdef np.ndarray[np.float32_t,ndim=1] mod = np.zeros((n,),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=1] arg = np.zeros((n,),dtype=np.float32)
	for i in range(n):
		mod[i] = sqrt(rreal[i]*rreal[i] + iimag[i]*iimag[i])
		arg[i] = atan2(iimag[i], rreal[i])
	return mod, arg

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dpolar(double[:] rreal, double[:] iimag):
	'''
	Present a complex number in its polar form given its real and imaginary part
	'''
	cdef int i, n = rreal.shape[0]
	cdef np.ndarray[np.double_t,ndim=1] mod = np.zeros((n,),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=1] arg = np.zeros((n,),dtype=np.double)
	for i in range(n):
		mod[i] = sqrt(rreal[i]*rreal[i] + iimag[i]*iimag[i])
		arg[i] = atan2(iimag[i], rreal[i])
	return mod, arg

@cr('math.polar')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def polar(real[:] rreal, real[:] iimag):
	r'''
	Polar form of complex numbers given by their real and imaginary parts.

	Args:
		rreal (np.ndarray): Real parts.
		iimag (np.ndarray): Imaginary parts.

	Returns:
		tuple[np.ndarray, np.ndarray]: Modulus and argument (in radians).
	'''
	if real is double:
		return _dpolar(rreal,iimag)
	else:
		return _spolar(rreal,iimag)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=2] _scholesky(float[:,::1] A):
	'''
	Compute the Lower Cholesky decomposition of matrix A.
	'''
	cdef int n = A.shape[0]
	# The C routine overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_scholesky(&A[0,0], n)
	if not retval == 0: raiseError('Problems computing Cholesky factorization!')
	return np.asarray(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=2] _dcholesky(double[:,::1] A):
	'''
	Compute the Lower Cholesky decomposition of matrix A.
	'''
	cdef int n = A.shape[0]
	# The C routine overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_dcholesky(&A[0,0], n)
	if not retval == 0: raiseError('Problems computing Cholesky factorization!')
	return np.asarray(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _ccholesky(np.complex64_t[:,::1] A):
	'''
	Compute the Lower Cholesky decomposition of matrix A.
	'''
	cdef int n = A.shape[0]
	# The C routine overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_ccholesky(&A[0,0], n)
	if not retval == 0: raiseError('Problems computing Cholesky factorization!')
	return np.asarray(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zcholesky(np.complex128_t[:,::1] A):
	'''
	Compute the Lower Cholesky decomposition of matrix A.
	'''
	cdef int n = A.shape[0]
	# The C routine overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_zcholesky(&A[0,0], n)
	if not retval == 0: raiseError('Problems computing Cholesky factorization!')
	return np.asarray(A)

@cr('math.cholesky')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def cholesky(real_full[:,::1] A):
	r'''
	Lower Cholesky factor of a Hermitian positive definite matrix.

	Args:
		A (np.ndarray): Matrix A (M,M).

	Returns:
		np.ndarray: Lower triangular matrix L (M,M) such that A = L L^H.
	'''
	if real_full is np.complex128_t:
		return _zcholesky(A)
	elif real_full is np.complex64_t:
		return _ccholesky(A)
	elif real_full is double:
		return _dcholesky(A)
	else:
		return _scholesky(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cvandermonde(float[::1] rreal, float[::1] iimag, int m, int n):
	'''
	Builds a Vandermonde matrix of (m x n) with the real and
	imaginary parts of the eigenvalues
	'''
	cdef np.ndarray[np.complex64_t,ndim=2] vand = np.zeros((m,n),dtype=np.complex64)
	c_cvandermonde(&vand[0,0], &rreal[0], &iimag[0], m, n)
	return np.asarray(vand)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zvandermonde(double[::1] rreal, double[::1] iimag, int m, int n):
	'''
	Builds a Vandermonde matrix of (m x n) with the real and
	imaginary parts of the eigenvalues
	'''
	cdef np.ndarray[np.complex128_t,ndim=2] vand = np.zeros((m,n),dtype=np.complex128)
	c_zvandermonde(&vand[0,0], &rreal[0], &iimag[0], m, n)
	return np.asarray(vand)

@cr('math.vandermonde')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def vandermonde(real[::1] rreal, real[::1] iimag, int m, int n):
	r'''
	Vandermonde matrix of the eigenvalues mu = real + i imag.

	Column j holds mu**j.

	Args:
		rreal (np.ndarray): Real parts of the eigenvalues (M,).
		iimag (np.ndarray): Imaginary parts of the eigenvalues (M,).
		m (int): Number of rows (the number of eigenvalues).
		n (int): Number of columns.

	Returns:
		np.ndarray: Complex Vandermonde matrix (m,n).
	'''
	if real is double:
		return _zvandermonde(rreal,iimag,m,n)
	else:
		return _cvandermonde(rreal,iimag,m,n)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cvandermondeTime(float[::1] rreal, float[::1] iimag, int m, float[::1] t):
	'''
	Builds a Vandermonde matrix of (m x n) with the real and
	imaginary parts of the eigenvalues for a certain timesteps
	'''
	cdef int n = t.shape[0]
	cdef np.ndarray[np.complex64_t,ndim=2] vand = np.zeros((m,n),dtype=np.complex64)
	c_cvandermonde_time(&vand[0,0], &rreal[0], &iimag[0], m, n, &t[0])
	return np.asarray(vand)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zvandermondeTime(double[::1] rreal, double[::1] iimag, int m, double[::1] t):
	'''
	Builds a Vandermonde matrix of (m x n) with the real and
	imaginary parts of the eigenvalues for a certain timesteps
	'''
	cdef int n = t.shape[0]
	cdef np.ndarray[np.complex128_t,ndim=2] vand = np.zeros((m,n),dtype=np.complex128)
	c_zvandermonde_time(&vand[0,0], &rreal[0], &iimag[0], m, n, &t[0])
	return np.asarray(vand)

@cr('math.vandermondeTime')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def vandermondeTime(real[::1] rreal, real[::1] iimag, int m, real[::1] time):
	r'''
	Vandermonde matrix of the eigenvalues mu = real + i imag at given instants.

	Column j holds mu**time[j]; time counts time steps.

	Args:
		rreal (np.ndarray): Real parts of the eigenvalues (M,).
		iimag (np.ndarray): Imaginary parts of the eigenvalues (M,).
		m (int): Number of rows (the number of eigenvalues).
		time (np.ndarray): Instants, in time steps (N,).

	Returns:
		np.ndarray: Complex Vandermonde matrix (m,N).
	'''
	if real is double:
		return _zvandermondeTime(rreal,iimag,m,time)
	else:
		return _cvandermondeTime(rreal,iimag,m,time)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=1] _sdiag(float[:,::1] A):
	'''
	Returns the diagonal of A (A is a square matrix)
	'''
	cdef int m = A.shape[0]
	cdef int ii
	cdef np.ndarray[np.float32_t,ndim=1] B = np.zeros((m,),dtype=np.float32)
	c_sdiag(&A[0,0], &B[0], m)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=1] _ddiag(double[:,::1] A):
	'''
	Returns the diagonal of A (A is a square matrix)
	'''
	cdef int m = A.shape[0]
	cdef int ii
	cdef np.ndarray[np.double_t,ndim=1] B = np.zeros((m,),dtype=np.double)
	c_ddiag(&A[0,0], &B[0], m)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=1] _cdiag(np.complex64_t[:,::1] A):
	'''
	Returns the diagonal of A (A is a square matrix)
	'''
	cdef int m = A.shape[0]
	cdef int ii
	cdef np.ndarray[np.complex64_t,ndim=1] B = np.zeros((m,),dtype=np.complex64)
	c_cdiag(&A[0,0], &B[0], m)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=1] _zdiag(np.complex128_t[:,::1] A):
	'''
	Returns the diagonal of A (A is a square matrix)
	'''
	cdef int m = A.shape[0]
	cdef int ii
	cdef np.ndarray[np.complex128_t,ndim=1] B = np.zeros((m,),dtype=np.complex128)
	c_zdiag(&A[0,0], &B[0], m)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=2] _sdiag2(float[::1] A):
	'''
	Returns a matrix with A in its diagonal
	'''
	cdef int m = A.shape[0]
	cdef int ii
	cdef int jj
	cdef np.ndarray[np.float32_t,ndim=2] B = np.zeros((m,m),dtype=np.float32)
	c_sdiag2(&A[0], &B[0,0], m)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=2] _ddiag2(double[::1] A):
	'''
	Returns a matrix with A in its diagonal
	'''
	cdef int m = A.shape[0]
	cdef int ii
	cdef np.ndarray[np.double_t,ndim=2] B = np.zeros((m,m),dtype=np.double)
	c_ddiag2(&A[0], &B[0,0], m)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cdiag2(np.complex64_t[::1] A):
	'''
	Returns a matrix with A in its diagonal
	'''
	cdef int m = A.shape[0]
	cdef int ii
	cdef int jj
	cdef np.ndarray[np.complex64_t,ndim=2] B = np.zeros((m,m),dtype=np.complex64)
	c_cdiag2(&A[0], &B[0,0], m)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zdiag2(np.complex128_t[::1] A):
	'''
	Returns a matrix with A in its diagonal
	'''
	cdef int m = A.shape[0]
	cdef int ii
	cdef np.ndarray[np.complex128_t,ndim=2] B = np.zeros((m,m),dtype=np.complex128)
	c_zdiag2(&A[0], &B[0,0], m)
	return B

@cr('math.diag')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def diag(np.ndarray A):
	r'''
	Diagonal of a matrix, or diagonal matrix built from a vector.

	Args:
		A (np.ndarray): Matrix (M,M) or vector (M,).

	Returns:
		np.ndarray: Diagonal of A (M,) if A is a matrix, or a matrix (M,M) with A on its diagonal if A is a vector.
	'''
	if A.ndim == 1:
		if A.dtype in [np.float64,np.double]:
			return _ddiag2(A)
		elif A.dtype == np.complex64:
			return _cdiag2(A)
		elif A.dtype == np.complex128:
			return _zdiag2(A)
		else:
			return _sdiag2(A)
	else:
		if A.dtype in [np.float64,np.double]:
			return _ddiag(A)
		elif A.dtype == np.complex64:
			return _cdiag(A)
		elif A.dtype == np.complex128:
			return _zdiag(A)
		else:
			return _sdiag(A)		

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cconj(np.complex64_t[:,::1] A):
	'''
	Returns the pointwise conjugate of A
	'''
	cdef int m = A.shape[0]
	cdef int n = A.shape[1]
	cdef int ii
	cdef int jj
	cdef np.ndarray[np.complex64_t,ndim=2] B = np.zeros((m,n),dtype=np.complex64)
	c_cconj(&A[0,0], &B[0,0], m, n)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zconj(np.complex128_t[:,::1] A):
	'''
	Returns the pointwise conjugate of A
	'''
	cdef int m = A.shape[0]
	cdef int n = A.shape[1]
	cdef int ii
	cdef int jj
	cdef np.ndarray[np.complex128_t,ndim=2] B = np.zeros((m,n),dtype=np.complex128)
	c_zconj(&A[0,0], &B[0,0], m, n)
	return B

@cr('math.conj')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def conj(fullM A):
	r'''
	Complex conjugate.

	Args:
		A (np.ndarray): Vector or matrix, real or complex.

	Returns:
		np.ndarray: Conjugate of A (a copy for a real A), with the shape of A.
	'''
	# A vector is conjugated as a single row (1,N) and returned as a vector (N)
	if fullM is np.complex128_t[:,::1]:
		return _zconj(A)
	elif fullM is np.complex64_t[:,::1]:
		return _cconj(A)
	elif fullM is np.complex128_t[::1]:
		return _zconj(np.asarray(A).reshape(1,-1)).reshape(-1)
	elif fullM is np.complex64_t[::1]:
		return _cconj(np.asarray(A).reshape(1,-1)).reshape(-1)
	else:
		# A real array is its own conjugate: return a copy, as numpy
		return np.array(A,copy=True)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=2] _sinv(float[:,::1] A):
	'''
	Returns the inverse of A
	'''
	# LAPACK overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_sinv(&A[0,0], A.shape[0], A.shape[1])
	# A singular matrix has no inverse (the Python version raises too)
	if not retval == 0: raiseError('Problems computing the inverse!')
	return np.asarray(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=2] _dinv(double[:,::1] A):
	'''
	Returns the inverse of A
	'''
	# LAPACK overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_dinv(&A[0,0], A.shape[0], A.shape[1])
	# A singular matrix has no inverse (the Python version raises too)
	if not retval == 0: raiseError('Problems computing the inverse!')
	return np.asarray(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cinv(np.complex64_t[:,::1] A):
	'''
	Returns the inverse of A
	'''
	# LAPACK overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_cinv(&A[0,0], A.shape[0], A.shape[1])
	# A singular matrix has no inverse (the Python version raises too)
	if not retval == 0: raiseError('Problems computing the inverse!')
	return np.asarray(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zinv(np.complex128_t[:,::1] A):
	'''
	Returns the inverse of A
	'''
	# LAPACK overwrites the matrix: work on a copy, as the Python version leaves A untouched
	A = A.copy()
	retval = c_zinv(&A[0,0], A.shape[0], A.shape[1])
	# A singular matrix has no inverse (the Python version raises too)
	if not retval == 0: raiseError('Problems computing the inverse!')
	return np.asarray(A)

@cr('math.inv')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def inv(real_full[:,::1] A):
	r'''
	Inverse of a square matrix.

	Args:
		A (np.ndarray): Matrix A (M,M).

	Returns:
		np.ndarray: Inverse of A (M,M).
	'''
	if real_full is np.complex128_t:
		return _zinv(A)
	elif real_full is np.complex64_t:
		return _cinv(A)
	elif real_full is double:
		return _dinv(A)
	else:
		return _sinv(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=2] _sflip(float[:,::1] A):
	'''
	Returns A with the order of its entries reversed along both axes
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] B = np.zeros((m,n),dtype=np.float32)
	c_sflip(&B[0,0],&A[0,0],m,n)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=2] _dflip(double[:,::1] A):
	'''
	Returns A with the order of its entries reversed along both axes
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] B = np.zeros((m,n),dtype=np.double)
	c_dflip(&B[0,0],&A[0,0],m,n)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cflip(np.complex64_t[:,::1] A):
	'''
	Returns A with the order of its entries reversed along both axes
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex64_t,ndim=2] B = np.zeros((m,n),dtype=np.complex64)
	c_cflip(&B[0,0],&A[0,0],m,n)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zflip(np.complex128_t[:,::1] A):
	'''
	Returns A with the order of its entries reversed along both axes
	'''
	cdef int m = A.shape[0], n = A.shape[1]
	cdef np.ndarray[np.complex128_t,ndim=2] B = np.zeros((m,n),dtype=np.complex128)
	c_zflip(&B[0,0],&A[0,0],m,n)
	return B

@cr('math.flip')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def flip(real_full[:,::1] A):
	r'''
	Reverse the order of the entries of an array along every axis.

	Args:
		A (np.ndarray): Matrix A (M,N).

	Returns:
		np.ndarray: Flipped A (M,N).
	'''
	if real_full is np.complex128_t:
		return _zflip(A)
	elif real_full is np.complex64_t:
		return _cflip(A)
	elif real_full is double:
		return _dflip(A)
	else:
		return _sflip(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=2] _cdagger(np.complex64_t[:,::1] A):
	'''
	Returns the dagger of A
	'''
	cdef int m = A.shape[0]
	cdef int n = A.shape[1]
	cdef int ii
	cdef int jj
	cdef np.ndarray[np.complex64_t,ndim=2] B = np.zeros((n,m),dtype=np.complex64)
	c_cdagger(&A[0,0], &B[0,0], m, n)
	return B

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=2] _zdagger(np.complex128_t[:,::1] A):
	'''
	Returns the dagger of A
	'''
	cdef int m = A.shape[0]
	cdef int n = A.shape[1]
	cdef int ii
	cdef int jj
	cdef np.ndarray[np.complex128_t,ndim=2] B = np.zeros((n,m),dtype=np.complex128)
	c_zdagger(&A[0,0], &B[0,0], m, n)
	return B

@cr('math.dagger')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def dagger(real_full[:,::1] A):
	r'''
	Conjugate transpose of a matrix.

	Args:
		A (np.ndarray): Matrix A (M,N).

	Returns:
		np.ndarray: Conjugate transpose of A (N,M).
	'''
	if real_full is np.complex128_t:
		return _zdagger(A)
	elif real_full is np.complex64_t:
		return _cdagger(A)
	elif real_full is double:
		return _dtranspose(A)
	else:
		return _stranspose(A)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=1] _sabs(float[::1] v):
	'''
	Pointwise absolute value of a real vector
	'''
	cdef int n = v.shape[0]
	cdef np.ndarray[np.float32_t,ndim=1] out = np.empty((n,),dtype=np.float32)
	c_svector_abs(&out[0],&v[0],n)
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=1] _dabs(double[::1] v):
	'''
	Pointwise absolute value of a real vector
	'''
	cdef int n = v.shape[0]
	cdef np.ndarray[np.double_t,ndim=1] out = np.empty((n,),dtype=np.double)
	c_dvector_abs(&out[0],&v[0],n)
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=1] _cabs(np.complex64_t[::1] v):
	'''
	Pointwise modulus of a complex vector
	'''
	cdef int n = v.shape[0]
	cdef np.ndarray[np.float32_t,ndim=1] out = np.empty((n,),dtype=np.float32)
	c_cvector_abs(&out[0],&v[0],n)
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=1] _zabs(np.complex128_t[::1] v):
	'''
	Pointwise modulus of a complex vector
	'''
	cdef int n = v.shape[0]
	cdef np.ndarray[np.double_t,ndim=1] out = np.empty((n,),dtype=np.double)
	c_zvector_abs(&out[0],&v[0],n)
	return out

@cr('math.abs')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def abs(fullM v):
	r'''
	Pointwise absolute value (modulus for complex values).

	Args:
		v (np.ndarray): Vector (M,) or matrix (M,N), real or complex.

	Returns:
		np.ndarray: Absolute value of v, real, with the shape of v.
	'''
	# The entries are processed as a flat vector and the result takes the shape of v
	a = np.asarray(v)
	if fullM is np.complex128_t[::1] or fullM is np.complex128_t[:,::1]:
		return _zabs(a.reshape(-1)).reshape(a.shape)
	elif fullM is np.complex64_t[::1] or fullM is np.complex64_t[:,::1]:
		return _cabs(a.reshape(-1)).reshape(a.shape)
	elif fullM is double[::1] or fullM is double[:,::1]:
		return _dabs(a.reshape(-1)).reshape(a.shape)
	else:
		return _sabs(a.reshape(-1)).reshape(a.shape)
