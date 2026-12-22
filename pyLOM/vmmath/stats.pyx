#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - statistics.
#
# Last rev: 17/12/2026

cimport cython
cimport numpy as np

import numpy as np

from .cfuncs    cimport c_sRMSE, c_sRMSE_relative, c_sMAE, c_sr2, c_sMRE_array
from .cfuncs    cimport c_dRMSE, c_dRMSE_relative, c_dMAE, c_dr2, c_dMRE_array
from .cfuncs    cimport c_cRMSE, c_cRMSE_relative, c_cMAE, c_cr2, c_cMRE_array
from .cfuncs    cimport c_zRMSE, c_zRMSE_relative, c_zMAE, c_zr2, c_zMRE_array
from .cfuncs    cimport real_full
from ..utils.cr  import cr

ctypedef fused real:
	float
	double

ctypedef fused realM:
	float[::1]
	double[::1]
	np.complex64_t[::1]
	np.complex128_t[::1]
	float[:,::1]
	double[:,::1]
	np.complex64_t[:,::1]
	np.complex128_t[:,::1]


@cr('math.RMSE')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def RMSE(realM A, realM B, int relative=True):
	r'''
	Root mean square error between two arrays distributed over the MPI ranks.

	Args:
		A (np.ndarray): Local part of the reference array.
		B (np.ndarray): Local part of the approximation, with the shape of A.
		relative (bool, optional): Divide by the norm of A instead of the number of entries (default: ``True``).

	Returns:
		float: ``sqrt(sum(|A-B|^2)/sum(|A|^2))`` if relative, else the root mean square of ``|A-B|``; the same on every rank.
	'''
	cdef int m = A.shape[0], n = A.shape[1] if A.ndim > 1 else 1
	if realM is np.complex128_t[::1]:
		return c_zRMSE_relative(&A[0],&B[0],m,n) if relative else c_zRMSE(&A[0],&B[0],m,n)
	elif realM is np.complex128_t[:,::1]:
		return c_zRMSE_relative(&A[0,0],&B[0,0],m,n) if relative else c_zRMSE(&A[0,0],&B[0,0],m,n)
	elif realM is np.complex64_t[::1]:
		return c_cRMSE_relative(&A[0],&B[0],m,n) if relative else c_cRMSE(&A[0],&B[0],m,n)
	elif realM is np.complex64_t[:,::1]:
		return c_cRMSE_relative(&A[0,0],&B[0,0],m,n) if relative else c_cRMSE(&A[0,0],&B[0,0],m,n)
	elif realM is double[::1]:
		return c_dRMSE_relative(&A[0],&B[0],m,n) if relative else c_dRMSE(&A[0],&B[0],m,n)
	elif realM is double[:,::1]:
		return c_dRMSE_relative(&A[0,0],&B[0,0],m,n) if relative else c_dRMSE(&A[0,0],&B[0,0],m,n)
	elif realM is float[::1]:
		return c_sRMSE_relative(&A[0],&B[0],m,n) if relative else c_sRMSE(&A[0],&B[0],m,n)
	else:
		return c_sRMSE_relative(&A[0,0],&B[0,0],m,n) if relative else c_sRMSE(&A[0,0],&B[0,0],m,n)

@cr('math.MAE')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def MAE(realM A, realM B):
	r'''
	Mean absolute error between two arrays distributed over the MPI ranks.

	Args:
		A (np.ndarray): Local part of the reference array.
		B (np.ndarray): Local part of the approximation, with the shape of A.

	Returns:
		float: Mean of abs(A-B), the same on every rank.
	'''
	cdef int m = A.shape[0], n = A.shape[1] if A.ndim > 1 else 1
	if realM is np.complex128_t[::1]:
		return c_zMAE(&A[0],&B[0],m,n)
	elif realM is np.complex128_t[:,::1]:
		return c_zMAE(&A[0,0],&B[0,0],m,n)
	elif realM is np.complex64_t[::1]:
		return c_cMAE(&A[0],&B[0],m,n)
	elif realM is np.complex64_t[:,::1]:
		return c_cMAE(&A[0,0],&B[0,0],m,n)
	elif realM is double[::1]:
		return c_dMAE(&A[0],&B[0],m,n)
	elif realM is double[:,::1]:
		return c_dMAE(&A[0,0],&B[0,0],m,n)
	elif realM is float[::1]:
		return c_sMAE(&A[0],&B[0],m,n)
	else:
		return c_sMAE(&A[0,0],&B[0,0],m,n)

@cr('math.r2')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def r2(realM A, realM B):
	r'''
	Coefficient of determination between two arrays distributed over the MPI ranks.

	Args:
		A (np.ndarray): Local part of the reference array.
		B (np.ndarray): Local part of the approximation, with the shape of A.

	Returns:
		float: ``1 - sum(|A-B|^2)/sum(|A-mean(A)|^2)``, the same on every rank.
	'''
	cdef int m = A.shape[0], n = A.shape[1] if A.ndim > 1 else 1
	if realM is np.complex128_t[::1]:
		return c_zr2(&A[0],&B[0],m,n)
	elif realM is np.complex128_t[:,::1]:
		return c_zr2(&A[0,0],&B[0,0],m,n)
	elif realM is np.complex64_t[::1]:
		return c_cr2(&A[0],&B[0],m,n)
	elif realM is np.complex64_t[:,::1]:
		return c_cr2(&A[0,0],&B[0,0],m,n)
	elif realM is double[::1]:
		return c_dr2(&A[0],&B[0],m,n)
	elif realM is double[:,::1]:
		return c_dr2(&A[0,0],&B[0,0],m,n)
	elif realM is float[::1]:
		return c_sr2(&A[0],&B[0],m,n)
	else:
		return c_sr2(&A[0,0],&B[0,0],m,n)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _sMRE_array(float[:,::1] A, float[:,::1] B, int axis=1):
	'''
	Mean relative error computed along a certain axis of the array.
	'''
	cdef int m = A.shape[0], n = A.shape[1], ldim = n if axis == 0 else m
	cdef np.ndarray[np.float32_t,ndim=1] out = np.zeros((ldim,),dtype=np.float32)
	c_sMRE_array(&out[0],&A[0,0],&B[0,0],m,n,axis)
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dMRE_array(double[:,::1] A, double[:,::1] B, int axis=1):
	'''
	Mean relative error computed along a certain axis of the array.
	'''
	cdef int m = A.shape[0], n = A.shape[1], ldim = n if axis == 0 else m
	cdef np.ndarray[np.double_t,ndim=1] out = np.zeros((ldim,),dtype=np.double)
	c_dMRE_array(&out[0],&A[0,0],&B[0,0],m,n,axis)
	return out

def _cMRE_array(np.complex64_t[:,::1] A, np.complex64_t[:,::1] B, int axis=1):
	'''
	Mean relative error computed along a certain axis of a complex array.
	'''
	cdef int m = A.shape[0], n = A.shape[1], ldim = n if axis == 0 else m
	cdef np.ndarray[np.float32_t,ndim=1] out = np.zeros((ldim,),dtype=np.float32)
	c_cMRE_array(&out[0],&A[0,0],&B[0,0],m,n,axis)
	return out

def _zMRE_array(np.complex128_t[:,::1] A, np.complex128_t[:,::1] B, int axis=1):
	'''
	Mean relative error computed along a certain axis of a complex array.
	'''
	cdef int m = A.shape[0], n = A.shape[1], ldim = n if axis == 0 else m
	cdef np.ndarray[np.double_t,ndim=1] out = np.zeros((ldim,),dtype=np.double)
	c_zMRE_array(&out[0],&A[0,0],&B[0,0],m,n,axis)
	return out

@cr('math.MRE_array')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def MRE_array(real_full[:,::1] A, real_full[:,::1] B, int axis=1):
	r'''
	Relative root mean square error computed along a certain axis of the array.

	Args:
		A (np.ndarray): reference field, real or complex, distributed by rows.
		B (np.ndarray): approximation of A, with the same shape.
		axis (int, optional): along which axis the MRE will be computed (default: ``1``).

	Returns:
		np.ndarray: Relative error ``sqrt(sum(|A-B|^2)/sum(|A|^2))`` along the axis, with A the reference: one value per local row for axis 1, one value per column, the same on every rank, for axis 0.
	'''
	if real_full is np.complex128_t:
		return _zMRE_array(A,B,axis)
	elif real_full is np.complex64_t:
		return _cMRE_array(A,B,axis)
	elif real_full is double:
		return _dMRE_array(A,B,axis)
	else:
		return _sMRE_array(A,B,axis)




