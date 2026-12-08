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

from .cfuncs   cimport real, c_sleast_squares, c_sridge_regression, c_dleast_squares, c_dridge_regression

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

@cr('math.least_squares')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def least_squares(real[:,::1] A, real[::1] b):
	r'''
	Least squares solution of A x = b from the normal equations.

	Computes x = (A^T A)^-1 A^T b.

	Args:
		A (np.ndarray): Matrix A (M,N), with full column rank.
		b (np.ndarray): Right hand side (M,).

	Returns:
		np.ndarray: Solution x (N,).
	'''
	if real is double:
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

@cr('math.ridge_regresion')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def ridge_regresion(real[:,::1] A, real[::1] b, real lam):
	r'''
	Ridge regression: least squares with a Tikhonov penalty.

	Minimizes ||A x - b||^2 + lam ||x||^2 by solving the least squares problem of
	A stacked over sqrt(lam) I.

	Args:
		A (np.ndarray): Matrix A (M,N).
		b (np.ndarray): Right hand side (M,).
		lam (float): Regularization weight.

	Returns:
		np.ndarray: Solution x (N,).
	'''
	if real is double:
		return _dridge_regression(A,b,lam)
	else:
		return _sridge_regression(A,b,lam)