#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - truncation.
#
# Last rev: 17/12/2026

cimport cython
cimport numpy as np

import numpy as np

from libc.math  cimport fabs
from .cfuncs    cimport real, c_svector_norm, c_dvector_norm, c_svector_sum, c_dvector_sum, c_senergy, c_denergy, c_slocal_energy, c_dlocal_energy
from .cfuncs    cimport real_full, c_cenergy, c_zenergy, c_clocal_energy, c_zlocal_energy
from ..utils.cr  import cr


@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef int _scompute_truncation_residual(float[::1] S, float r):
	'''
	Compute the truncation residual.
	r must be a float precision (r<1) where:
		- r > 0: target residual
		- r < 0: fraction of cumulative energy to retain
	'''
	cdef int ii, N = 0, nS = S.shape[0]
	cdef float normS, accumulative
	if r > 0:
		normS = c_svector_norm(&S[0],0,nS)
		for ii in range(nS):
			accumulative = c_svector_norm(&S[0],ii,nS)/normS
			if accumulative < r: break
			N += 1
	else:
		r = fabs(r)
		normS = c_svector_sum(&S[0],0,nS)
		accumulative = 0
		for ii in range(nS):
			accumulative += S[ii]/normS
			N += 1		
			if accumulative > r: break
	return N

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef int _dcompute_truncation_residual(double[::1] S, double r):
	'''
	Compute the truncation residual.
	r must be a float precision (r<1) where:
		- r > 0: target residual
		- r < 0: fraction of cumulative energy to retain
	'''
	cdef int ii, N = 0, nS = S.shape[0]
	cdef double normS, accumulative
	if r > 0:
		normS = c_dvector_norm(&S[0],0,nS)
		for ii in range(nS):
			accumulative = c_dvector_norm(&S[0],ii,nS)/normS
			if accumulative < r: break
			N += 1
	else:
		r = fabs(r)
		normS = c_dvector_sum(&S[0],0,nS)
		accumulative = 0
		for ii in range(nS):
			accumulative += S[ii]/normS
			N += 1		
			if accumulative > r: break
	return N

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def compute_truncation_residual(real[::1] S, real r):
	r'''
	Number of modes to keep for a target residual or energy fraction.

	Args:
		S (np.ndarray): Singular values, in decreasing order (N,).
		r (float): Truncation criterion, with -1 <= r < 1. If r > 0 it is the target residual: the modes are kept while the norm of the singular values left out, relative to the norm of all of them, is at least r. If r < 0, abs(r) is the fraction of the cumulative sum of the singular values to retain.

	Returns:
		int: Number of modes to keep.
	'''
	if real is double:
		return _dcompute_truncation_residual(S,r)
	else:
		return _scompute_truncation_residual(S,r)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef float _senergy(float[:,::1] A, float[:,::1] B):
	'''
	Compute RMSE between X_POD and X
	'''
	cdef int m = A.shape[0], n = B.shape[1]
	cdef float Ek = 0.
	Ek = c_senergy(&A[0,0],&B[0,0],m,n)
	return Ek

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef double _denergy(double[:,::1] A, double[:,::1] B):
	'''
	Compute RMSE between X_POD and X
	'''
	cdef int m = A.shape[0], n = B.shape[1]
	cdef double Ek = 0.
	Ek = c_denergy(&A[0,0],&B[0,0],m,n)
	return Ek

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef float _cenergy(np.complex64_t[:,::1] A, np.complex64_t[:,::1] B):
	'''
	Reconstruction energy of complex data
	'''
	cdef int m = A.shape[0], n = B.shape[1]
	return c_cenergy(&A[0,0],&B[0,0],m,n)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef double _zenergy(np.complex128_t[:,::1] A, np.complex128_t[:,::1] B):
	'''
	Reconstruction energy of complex data
	'''
	cdef int m = A.shape[0], n = B.shape[1]
	return c_zenergy(&A[0,0],&B[0,0],m,n)

@cr('math.energy')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def energy(real_full[:,::1] original, real_full[:,::1] rec):
	r'''
	Fraction of the energy captured by a reconstruction, over all the ranks.

	Computes ``E = 1 - sum(|original - rec|^2) / sum(|original|^2)``, with the sums
	reduced over the MPI ranks, so every rank gets the same value.

	Energy as defined in Eivazi, H., Le Clainche, S., Hoyas, S. and Vinuesa, R.
	(2022), Towards extraction of orthogonal and parsimonious non-linear modes from
	turbulent flows, Expert Systems with Applications, 202, 117038,
	doi: 10.1016/j.eswa.2022.117038.

	Args:
		original (np.ndarray): Local part of the original data.
		rec (np.ndarray): Local part of the reconstructed data, with the shape of original.

	Returns:
		float: Energy fraction E.
	'''
	if real_full is np.complex128_t:
		return _zenergy(original,rec)
	elif real_full is np.complex64_t:
		return _cenergy(original,rec)
	elif real_full is double:
		return _denergy(original,rec)
	else:
		return _senergy(original,rec)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef float _slocal_energy(float[:,::1] A, float[:,::1] B):
	'''
	Compute RMSE between X_POD and X
	'''
	cdef int m = A.shape[0], n = B.shape[1]
	cdef float Ek = 0.
	Ek = c_slocal_energy(&A[0,0],&B[0,0],m,n)
	return Ek

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef double _dlocal_energy(double[:,::1] A, double[:,::1] B):
	'''
	Compute RMSE between X_POD and X
	'''
	cdef int m = A.shape[0], n = B.shape[1]
	cdef double Ek = 0.
	Ek = c_dlocal_energy(&A[0,0],&B[0,0],m,n)
	return Ek

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef float _clocal_energy(np.complex64_t[:,::1] A, np.complex64_t[:,::1] B):
	'''
	Reconstruction energy of complex data
	'''
	cdef int m = A.shape[0], n = B.shape[1]
	return c_clocal_energy(&A[0,0],&B[0,0],m,n)

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
cdef double _zlocal_energy(np.complex128_t[:,::1] A, np.complex128_t[:,::1] B):
	'''
	Reconstruction energy of complex data
	'''
	cdef int m = A.shape[0], n = B.shape[1]
	return c_zlocal_energy(&A[0,0],&B[0,0],m,n)

@cr('math.local_energy')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def local_energy(real_full[:,::1] original, real_full[:,::1] rec):
	r'''
	Fraction of the energy captured by a reconstruction, on local data only.

	Computes ``E = 1 - sum(|original - rec|^2) / sum(|original|^2)`` with the data of this
	rank alone (no communication).

	Energy as defined in Eivazi, H., Le Clainche, S., Hoyas, S. and Vinuesa, R.
	(2022), Towards extraction of orthogonal and parsimonious non-linear modes from
	turbulent flows, Expert Systems with Applications, 202, 117038,
	doi: 10.1016/j.eswa.2022.117038.

	Args:
		original (np.ndarray): Original data.
		rec (np.ndarray): Reconstructed data, with the shape of original.

	Returns:
		float: Energy fraction E.
	'''
	if real_full is np.complex128_t:
		return _zlocal_energy(original,rec)
	elif real_full is np.complex64_t:
		return _clocal_energy(original,rec)
	elif real_full is double:
		return _dlocal_energy(original,rec)
	else:
		return _slocal_energy(original,rec)
