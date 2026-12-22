#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - regression.
#
# Last rev: 27/10/2021

cimport cython
cimport numpy as np

import numpy as np

from .cfuncs   cimport real_full, c_sleast_squares, c_sridge_regression, c_dleast_squares, c_dridge_regression
from .cfuncs   cimport c_cleast_squares, c_cridge_regression, c_zleast_squares, c_zridge_regression

from ..utils.cr import cr
from ..utils.errors import raiseError


@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=1] _sleast_squares(float[:,::1] A, float[::1] b):
	'''
	Least squares regression
	(A^T * A)^-1 * A^T * b
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.float32_t,ndim=1] out = np.zeros((n,),dtype=np.float32)
	retval = c_sleast_squares(&out[0],&A[0,0],&b[0],m,n)
	if not retval == 0: raiseError('Problems computing the inverse of A^T A!')
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=1] _dleast_squares(double[:,::1] A, double[::1] b):
	'''
	Least squares regression
	(A^T * A)^-1 * A^T * b
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.double_t,ndim=1] out = np.zeros((n,),dtype=np.double)
	retval = c_dleast_squares(&out[0],&A[0,0],&b[0],m,n)
	if not retval == 0: raiseError('Problems computing the inverse of A^T A!')
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=1] _cleast_squares(np.complex64_t[:,::1] A, np.complex64_t[::1] b):
	'''
	Least squares regression
	(A^H * A)^-1 * A^H * b
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.complex64_t,ndim=1] out = np.zeros((n,),dtype=np.complex64)
	retval = c_cleast_squares(&out[0],&A[0,0],&b[0],m,n)
	if not retval == 0: raiseError('Problems computing the inverse of A^H A!')
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=1] _zleast_squares(np.complex128_t[:,::1] A, np.complex128_t[::1] b):
	'''
	Least squares regression
	(A^H * A)^-1 * A^H * b
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.complex128_t,ndim=1] out = np.zeros((n,),dtype=np.complex128)
	retval = c_zleast_squares(&out[0],&A[0,0],&b[0],m,n)
	if not retval == 0: raiseError('Problems computing the inverse of A^H A!')
	return out

@cr('math.least_squares')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def least_squares(real_full[:,::1] A, real_full[::1] b):
	r'''
	Least squares solution of A x = b from the normal equations.

	Computes x = (A^H A)^-1 A^H b, with A^H the conjugate transpose (A^T for a real A).

	Args:
		A (np.ndarray): Matrix A (M,N), real or complex, with full column rank.
		b (np.ndarray): Right hand side (M,).

	Returns:
		np.ndarray: Solution x (N,).
	'''
	if real_full is np.complex128_t:
		return _zleast_squares(A,b)
	elif real_full is np.complex64_t:
		return _cleast_squares(A,b)
	elif real_full is double:
		return _dleast_squares(A,b)
	else:
		return _sleast_squares(A,b)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.float32_t,ndim=1] _sridge_regression(float[:,::1] A, float[::1] b, float lam):
	'''
	Least squares regression
	(A^T * A)^-1 * A^T * b
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.float32_t,ndim=1] out = np.zeros((n,),dtype=np.float32)
	retval = c_sridge_regression(&out[0],&A[0,0],&b[0],lam,m,n)
	if not retval == 0: raiseError('Problems computing the inverse of A^T A!')
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.double_t,ndim=1] _dridge_regression(double[:,::1] A, double[::1] b, double lam):
	'''
	Least squares regression
	(A^T * A)^-1 * A^T * b
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.double_t,ndim=1] out = np.zeros((n,),dtype=np.double)
	retval = c_dridge_regression(&out[0],&A[0,0],&b[0],lam,m,n)
	if not retval == 0: raiseError('Problems computing the inverse of A^T A!')
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex64_t,ndim=1] _cridge_regression(np.complex64_t[:,::1] A, np.complex64_t[::1] b, float lam):
	'''
	Ridge regression
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.complex64_t,ndim=1] out = np.zeros((n,),dtype=np.complex64)
	retval = c_cridge_regression(&out[0],&A[0,0],&b[0],lam,m,n)
	if not retval == 0: raiseError('Problems computing the inverse of A^H A!')
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef np.ndarray[np.complex128_t,ndim=1] _zridge_regression(np.complex128_t[:,::1] A, np.complex128_t[::1] b, double lam):
	'''
	Ridge regression
	'''
	cdef int m = A.shape[0], n = A.shape[1], retval
	cdef np.ndarray[np.complex128_t,ndim=1] out = np.zeros((n,),dtype=np.complex128)
	retval = c_zridge_regression(&out[0],&A[0,0],&b[0],lam,m,n)
	if not retval == 0: raiseError('Problems computing the inverse of A^H A!')
	return out

@cr('math.ridge_regression')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def ridge_regression(real_full[:,::1] A, real_full[::1] b, double lam):
	r'''
	Ridge regression: least squares with a Tikhonov penalty.

	Minimizes ``||A x - b||^2 + lam ||x||^2`` by solving the least squares problem of
	A stacked over sqrt(lam) I.

	Args:
		A (np.ndarray): Matrix A (M,N), real or complex.
		b (np.ndarray): Right hand side (M,).
		lam (float): Regularization weight.

	Returns:
		np.ndarray: Solution x (N,).
	'''
	if real_full is np.complex128_t:
		return _zridge_regression(A,b,lam)
	elif real_full is np.complex64_t:
		return _cridge_regression(A,b,lam)
	elif real_full is double:
		return _dridge_regression(A,b,lam)
	else:
		return _sridge_regression(A,b,lam)