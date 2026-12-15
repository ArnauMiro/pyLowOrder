#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Python interface for POD.
#
# Last rev: 15/12/2026
from __future__ import print_function, division

cimport cython
cimport numpy as np

import numpy as np

from libc.stdlib     cimport malloc, free
from libc.string     cimport memcpy
from libc.math       cimport sqrt
from ..vmmath.cfuncs cimport real
from ..vmmath.cfuncs cimport c_svector_norm, c_smatmul, c_svecmat, c_stemporal_mean, c_ssubtract_mean, c_stemporal_variance, c_snorm_variance, c_ssvd, c_stsqr_svd, c_srandomized_svd, c_scompute_truncation_residual, c_scompute_truncation
from ..vmmath.cfuncs cimport c_dvector_norm, c_dmatmul, c_dvecmat, c_dtemporal_mean, c_dsubtract_mean, c_dtemporal_variance, c_dnorm_variance, c_dsvd, c_dtsqr_svd, c_drandomized_svd, c_dcompute_truncation_residual, c_dcompute_truncation

from ..utils.cr       import cr, cr_block
from ..utils.errors   import raiseError
from ..utils.mpi      import mpi_bcast
from ..utils.checks   import check_svd_method, check_divide_variance

# SVD methods of run (see utils.check_svd_method), as integer codes for the workers
cdef enum:
	METHOD_TSQR_SVD   = 0
	METHOD_SVD        = 1
	METHOD_RANDOMIZED = 2

cdef int _method_code(str method):
	if method == 'svd':        return METHOD_SVD
	if method == 'randomized': return METHOD_RANDOMIZED
	return METHOD_TSQR_SVD



## POD run method
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _srun(float[:,::1] X, bint remove_mean, int divide_variance, int method, int r, int q, int seed, float[:] W):
	'''
	Run POD analysis of a matrix X.

	Inputs:
		- X[ndims*nmesh,n_temp_snapshots]: data matrix
		- remove_mean:                     whether or not to remove the mean flow

	Returns:
		- U:  are the POD modes.
		- S:  are the singular values.
		- V:  are the right singular vectors.
	'''
	# Variables
	cdef int m = X.shape[0], n = X.shape[1], retval
	cdef float *X_mean
	cdef float *X_var
	cdef float *Y
	cdef float *Z
	cdef bint weighted = W is not None
	cdef float *W_sqrt = NULL
	cdef int i, k
	# Output arrays
	# Number of modes: r with 'randomized', n with 'tsqr_svd' (also on a rank with no rows), min(m,n) with 'svd'
	r = r if method == METHOD_RANDOMIZED else (min(m,n) if method == METHOD_SVD else n)
	cdef np.ndarray[np.float32_t,ndim=2] U = np.zeros((m,r),dtype=np.float32) 
	cdef np.ndarray[np.float32_t,ndim=1] S = np.zeros((r,) ,dtype=np.float32) 
	cdef np.ndarray[np.float32_t,ndim=2] V = np.zeros((r,n),dtype=np.float32) 
	# Allocate memory
	Y = <float*>malloc(m*n*sizeof(float))
	if remove_mean:
		with cr_block('POD.temporal_mean'):
			Z      = <float*>malloc(m*n*sizeof(float))
			X_mean = <float*>malloc(m*sizeof(float))
			# Compute temporal mean
			c_stemporal_mean(X_mean,&X[0,0],m,n)
			# Compute and subtract the temporal mean
			c_ssubtract_mean(Z,&X[0,0],X_mean,m,n)
			if divide_variance > 0:
				X_var = <float*>malloc(m*sizeof(float))
				c_stemporal_variance(X_var,&X[0,0],X_mean,m,n)
				# 'std' (1) divides by the standard deviation, 'var' (2) by the variance
				if divide_variance == 1:
					for i in range(m):
						X_var[i] = <float>sqrt(<double>X_var[i])
				c_snorm_variance(Y,Z,X_var,m,n)
				free(X_var)
			else:
				memcpy(Y,Z,m*n*sizeof(float))
			free(X_mean)
			free(Z)
	else:
		memcpy(Y,&X[0,0],m*n*sizeof(float))
	# Energy norm: scale the data by the square root of the diagonal of W
	if weighted:
		W_sqrt = <float*>malloc(m*sizeof(float))
		for i in range(m):
			W_sqrt[i] = <float>sqrt(<double>W[i])
		c_svecmat(W_sqrt,Y,m,n)
	# Compute SVD
	with cr_block('POD.SVD'):
		if method == METHOD_RANDOMIZED:
			retval = c_srandomized_svd(&U[0,0],&S[0],&V[0,0],Y,m,n,r,q,seed)
		elif method == METHOD_SVD:
			retval = c_ssvd(&U[0,0],&S[0],&V[0,0],Y,m,n)
		else:
			retval = c_stsqr_svd(&U[0,0],&S[0],&V[0,0],Y,m,n)
	free(Y)
	# Recover the physical, W-orthonormal modes from the transformed ones
	if weighted:
		k = U.shape[1]
		for i in range(m):
			W_sqrt[i] = 1.0/W_sqrt[i]
		c_svecmat(W_sqrt,&U[0,0],m,k)
		free(W_sqrt)
	# Return
	if not retval == 0: raiseError('Problems computing SVD!')
	return U,S,V

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _drun(double[:,::1] X, bint remove_mean, int divide_variance, int method, const int r, const int q, const int seed, double[:] W):
	'''
	Run POD analysis of a matrix X.

	Inputs:
		- X[ndims*nmesh,n_temp_snapshots]: data matrix
		- remove_mean:                     whether or not to remove the mean flow

	Returns:
		- U:  are the POD modes.
		- S:  are the singular values.
		- V:  are the right singular vectors.
	'''
	# Variables
	cdef int m = X.shape[0], n = X.shape[1], retval
	cdef double *X_mean
	cdef double *X_var
	cdef double *Y
	cdef double *Z
	cdef bint weighted = W is not None
	cdef double *W_sqrt = NULL
	cdef int i, k
	# Output arrays
	# Number of modes: r with 'randomized', n with 'tsqr_svd' (also on a rank with no rows), min(m,n) with 'svd'
	r = r if method == METHOD_RANDOMIZED else (min(m,n) if method == METHOD_SVD else n)
	cdef np.ndarray[np.double_t,ndim=2] U = np.zeros((m,r),dtype=np.double) 
	cdef np.ndarray[np.double_t,ndim=1] S = np.zeros((r,) ,dtype=np.double) 
	cdef np.ndarray[np.double_t,ndim=2] V = np.zeros((r,n),dtype=np.double) 
	# Allocate memory
	Y = <double*>malloc(m*n*sizeof(double))
	if remove_mean:
		with cr_block('POD.temporal_mean'):
			Z      = <double*>malloc(m*n*sizeof(double))
			X_mean = <double*>malloc(m*sizeof(double))
			# Compute temporal mean
			c_dtemporal_mean(X_mean,&X[0,0],m,n)
			# Compute and subtract the temporal mean
			c_dsubtract_mean(Z,&X[0,0],X_mean,m,n)
			if divide_variance > 0:
				X_var = <double*>malloc(m*sizeof(double))
				c_dtemporal_variance(X_var,&X[0,0],X_mean,m,n)
				# 'std' (1) divides by the standard deviation, 'var' (2) by the variance
				if divide_variance == 1:
					for i in range(m):
						X_var[i] = <double>sqrt(<double>X_var[i])
				c_dnorm_variance(Y,Z,X_var,m,n)
				free(X_var)
			else:
				memcpy(Y,Z,m*n*sizeof(double))
			free(X_mean)
			free(Z)
	else:
		memcpy(Y,&X[0,0],m*n*sizeof(double))
	# Energy norm: scale the data by the square root of the diagonal of W
	if weighted:
		W_sqrt = <double*>malloc(m*sizeof(double))
		for i in range(m):
			W_sqrt[i] = <double>sqrt(<double>W[i])
		c_dvecmat(W_sqrt,Y,m,n)
	# Compute SVD
	with cr_block('POD.SVD'):
		if method == METHOD_RANDOMIZED:
			retval = c_drandomized_svd(&U[0,0],&S[0],&V[0,0],Y,m,n,r,q,seed)
		elif method == METHOD_SVD:
			retval = c_dsvd(&U[0,0],&S[0],&V[0,0],Y,m,n)
		else:
			retval = c_dtsqr_svd(&U[0,0],&S[0],&V[0,0],Y,m,n)
	free(Y)
	# Recover the physical, W-orthonormal modes from the transformed ones
	if weighted:
		k = U.shape[1]
		for i in range(m):
			W_sqrt[i] = 1.0/W_sqrt[i]
		c_dvecmat(W_sqrt,&U[0,0],m,k)
		free(W_sqrt)
	# Return
	if not retval == 0: raiseError('Problems computing SVD!')
	return U,S,V

@cr('POD.run')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def run(real[:,::1] X, bint remove_mean=True, object divide_variance='none', str method='tsqr_svd', const int r=1, const int q=3, const int seed=-1, real[:] W=None):
	r'''
	Proper orthogonal decomposition of a snapshot matrix.

	The rows of X (points times components) are distributed over the MPI ranks;
	the snapshots are the columns.

	Args:
		X (np.ndarray): Local rows of the snapshot matrix (M,N).
		remove_mean (bool, optional): Subtract the temporal mean before the decomposition (default: ``True``).
		divide_variance (str, optional): Scaling of each row after removing the mean: ``'none'`` (no scaling), ``'std'`` (divide by its temporal standard deviation, so that every row has unit variance) or ``'var'`` (divide by its temporal variance); only used when remove_mean is True (default: ``'none'``).
		method (str, optional): SVD algorithm: ``'tsqr_svd'`` (parallel TSQR, at least as many rows as columns on each rank with rows), ``'svd'`` (LAPACK SVD, serial only, any shape, e.g. a wide latent space) or ``'randomized'`` (parallel randomized SVD of r modes, at least r rows on each rank with rows). Not the same option as the method of runMulti, which joins several datasets (default: ``'tsqr_svd'``).
		r (int, optional): Number of modes of the randomized SVD (default: ``1``).
		q (int, optional): Number of power iterations of the randomized SVD (default: ``3``).
		seed (int, optional): Seed of the random sketch; -1 picks a random seed. Only used with method='randomized' (default: ``-1``).
		W (np.ndarray, optional): Local rows of the diagonal of the inner product weight matrix (M,); no weighting when None (default: ``None``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Local rows of the spatial modes U (M,K), W-orthonormal (U^T W U = I) when W is given, singular values S (K,) and temporal coefficients VT (K,N).
	'''
	check_svd_method(method,X.shape[0],X.shape[1],r,caller='POD.run')
	cdef int imethod = _method_code(method)
	cdef int ivar    = check_divide_variance(divide_variance,caller='POD.run')
	# seed=-1 picks a random seed. Each rank holds some rows of A and the sketch is Y = A*Omega,
	# so every rank must draw the same Omega: rank 0 picks the seed and broadcasts it.
	# Seeds stay below 2**30 to leave room for the block offset of update_qr_streaming.
	seed = mpi_bcast(np.random.default_rng().integers(2**30)) if seed < 0 else seed
	if real is double:
		return _drun(X,remove_mean, ivar, imethod, r, q, seed, W)
	else:
		return _srun(X,remove_mean, ivar, imethod, r, q, seed, W)


## POD truncate method
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _struncate(float[:,::1] U, float[::1] S, float[:,::1] V, float r):
	'''
	Truncate POD matrices (U,S,V) given a residual r.

	Inputs:
		- U(m,n)  are the POD modes.
		- S(n)    are the singular values.
		- V(n,n)  are the right singular vectors.
		- r       target residual, number of modes, or cumulative energy threshold.
					* If r >= 1, it is treated as the number of modes.
					* If r < 1 and r > 0 it is treated as the residual target.
					* If r < 1 and r < 0 it is treated as the fraction of cumulative energy to retain.
					Note:  must be in (0,-1] and r = -1 is valid

	Returns:
		- U(m,N)  are the POD modes (truncated at N).
		- S(N)    are the singular values (truncated at N).
		- V(N,n)  are the right singular vectors (truncated at N).
	'''
	cdef int m = U.shape[0], n = V.shape[1], nmod = U.shape[1], N
	# Compute N using S
	# The residual runs over all the singular values: S can be shorter than the columns of V
	# (randomized POD, or one dataset of runMulti)
	N  = int(r) if r >=1 else c_scompute_truncation_residual(&S[0],r,S.shape[0])
	# More modes than available keeps them all, as the slicing of the Python version does
	N  = min(N,nmod,S.shape[0],V.shape[0])
	# Allocate output arrays
	cdef np.ndarray[np.float32_t,ndim=2] Ur = np.zeros((m,N),dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=1] Sr = np.zeros((N,), dtype=np.float32)
	cdef np.ndarray[np.float32_t,ndim=2] Vr = np.zeros((N,n),dtype=np.float32)
	# Truncate
	c_scompute_truncation(&Ur[0,0],&Sr[0],&Vr[0,0],&U[0,0],&S[0],&V[0,0],m,n,nmod,N)
	# Return
	return Ur, Sr, Vr

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dtruncate(double[:,::1] U, double[::1] S, double[:,::1] V, double r):
	'''
	Truncate POD matrices (U,S,V) given a residual r.

	Inputs:
		- U(m,n)  are the POD modes.
		- S(n)    are the singular values.
		- V(n,n)  are the right singular vectors.
		- r       target residual, number of modes, or cumulative energy threshold.
					* If r >= 1, it is treated as the number of modes.
					* If r < 1 and r > 0 it is treated as the residual target.
					* If r < 1 and r < 0 it is treated as the fraction of cumulative energy to retain.
					Note:  must be in (0,-1] and r = -1 is valid

	Returns:
		- U(m,N)  are the POD modes (truncated at N).
		- S(N)    are the singular values (truncated at N).
		- V(N,n)  are the right singular vectors (truncated at N).
	'''
	cdef int m = U.shape[0], n = V.shape[1], N, nmod = U.shape[1]
	# Compute N using S
	# The residual runs over all the singular values: S can be shorter than the columns of V
	# (randomized POD, or one dataset of runMulti)
	N  = int(r) if r >=1 else c_dcompute_truncation_residual(&S[0],r,S.shape[0])
	# More modes than available keeps them all, as the slicing of the Python version does
	N  = min(N,nmod,S.shape[0],V.shape[0])
	# Allocate output arrays
	cdef np.ndarray[np.double_t,ndim=2] Ur = np.zeros((m,N),dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=1] Sr = np.zeros((N,), dtype=np.double)
	cdef np.ndarray[np.double_t,ndim=2] Vr = np.zeros((N,n),dtype=np.double)
	# Truncate
	c_dcompute_truncation(&Ur[0,0],&Sr[0],&Vr[0,0],&U[0,0],&S[0],&V[0,0],m,n,nmod,N)
	# Return
	return Ur, Sr, Vr

@cr('POD.truncate')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def truncate(real[:,::1] U, real[::1] S, real[:,::1] V, real r=1e-8):
	r'''
	Truncate the POD matrices.

	Args:
		U (np.ndarray): Spatial modes (M,K).
		S (np.ndarray): Singular values (K,).
		V (np.ndarray): Temporal coefficients (K,N).
		r (float, optional): Truncation: the number of modes if r >= 1, the target residual if 0 < r < 1, and the fraction of the cumulative sum of the singular values to retain, abs(r), if -1 <= r < 0 (default: ``1e-8``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Truncated U (M,Nr), S (Nr,) and V (Nr,N).
	'''
	if real is double:
		return _dtruncate(U,S,V,r)
	else:
		return _struncate(U,S,V,r)


## POD reconstruct method
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _sreconstruct(float[:,::1] U, float[::1] S, float[:,::1] V):
	'''
	Reconstruct the flow given the POD decomposition matrices
	that can be possibly truncated.
	N is the truncated size
	n is the number of snapshots

	Inputs:
		- U(m,N)  are the POD modes.
		- S(N)    are the singular values.
		- V(N,n)  are the right singular vectors.

	Outputs
		- X(m,n)  is the reconstructed flow.
	'''
	cdef int m = U.shape[0], N = S.shape[0], n = V.shape[1]
	cdef np.ndarray[np.float32_t,ndim=2] X = np.zeros((m,n),dtype=np.float32)
	cdef float *Vtmp
	# The C product reads U with N columns: other sizes fail in the Python version too
	if U.shape[1] != N or V.shape[0] != N:
		raiseError(f'U is {U.shape[0]}x{U.shape[1]}, S has {N} values and V is {V.shape[0]}x{n}: the mode counts differ')
	# Copy V to Vtmp so V is not modified by the routine
	Vtmp = <float*>malloc(N*n*sizeof(float))
	memcpy(Vtmp,&V[0,0],N*n*sizeof(float))
	# Scale V by S doing V' = diag(S) x V
	c_svecmat(&S[0],Vtmp,N,n)
	# Compute X = U x V'
	c_smatmul(&X[0,0],&U[0,0],Vtmp,m,n,N)
	# Return
	free(Vtmp)
	return X

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dreconstruct(double[:,::1] U, double[::1] S, double[:,::1] V):
	'''
	Reconstruct the flow given the POD decomposition matrices
	that can be possibly truncated.
	N is the truncated size
	n is the number of snapshots

	Inputs:
		- U(m,N)  are the POD modes.
		- S(N)    are the singular values.
		- V(N,n)  are the right singular vectors.

	Outputs
		- X(m,n)  is the reconstructed flow.
	'''
	cdef int m = U.shape[0], N = S.shape[0], n = V.shape[1]
	cdef np.ndarray[np.double_t,ndim=2] X = np.zeros((m,n),dtype=np.double)
	cdef double *Vtmp
	# The C product reads U with N columns: other sizes fail in the Python version too
	if U.shape[1] != N or V.shape[0] != N:
		raiseError(f'U is {U.shape[0]}x{U.shape[1]}, S has {N} values and V is {V.shape[0]}x{n}: the mode counts differ')
	# Copy V to Vtmp so V is not modified by the routine
	Vtmp = <double*>malloc(N*n*sizeof(double))
	memcpy(Vtmp,&V[0,0],N*n*sizeof(double))
	# Scale V by S doing V' = diag(S) x V
	c_dvecmat(&S[0],Vtmp,N,n)
	# Compute X = U x V'
	c_dmatmul(&X[0,0],&U[0,0],Vtmp,m,n,N)
	# Return
	free(Vtmp)
	return X

@cr('POD.reconstruct')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def reconstruct(real[:,::1] U, real[::1] S, real[:,::1] V):
	r'''
	Reconstruct the snapshots from the POD matrices, possibly truncated.

	Args:
		U (np.ndarray): Spatial modes (M,K).
		S (np.ndarray): Singular values (K,).
		V (np.ndarray): Temporal coefficients (K,N).

	Returns:
		np.ndarray: Reconstructed snapshots U diag(S) V (M,N).
	'''
	if real is double:
		return _dreconstruct(U,S,V)
	else:
		return _sreconstruct(U,S,V)
