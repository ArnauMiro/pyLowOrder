#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Python interface for POD.
#
# Last rev: 15/12/2026
from __future__ import print_function
import numpy as np

from ..utils.gpu    import cp
from ..vmmath       import vecmat, matmul, temporal_mean, subtract_mean, temporal_variance, norm_variance, svd, tsqr_svd, randomized_svd, compute_truncation_residual
from ..utils        import check_svd_method, check_divide_variance
from ..utils.cr     import cr_nvtx as cr, cr_nvtx_block


## POD run method
@cr('POD.run')
def run(X:np.ndarray, remove_mean:bool=True, divide_variance:str='none', method:str='tsqr_svd', r:int=1, q:int=3, seed:int=-1, W:np.ndarray=None):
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
	cnp = cp if type(X) is cp.ndarray else np
	check_svd_method(method,X.shape[0],X.shape[1],r,caller='POD.run')
	ivar = check_divide_variance(divide_variance,caller='POD.run')
	if remove_mean:
		with cr_nvtx_block('POD.temporal_mean'):
			# Compute temporal mean
			X_mean = temporal_mean(X)
			# Compute and subtract the temporal mean
			if ivar > 0:
				X_var = temporal_variance(X, X_mean)
				# 'std' divides by the standard deviation, 'var' by the variance
				Y     = norm_variance(X, X_mean, cnp.sqrt(X_var) if ivar == 1 else X_var)
			else:
				Y = subtract_mean(X,X_mean)
	else:
		Y = X.copy()
	# Energy norm: scale the data by the square root of the diagonal of W
	W_sqrt = None if W is None else cnp.sqrt(W)
	if W_sqrt is not None:
		Y = vecmat(W_sqrt,Y)
	# Compute SVD
	with cr_nvtx_block('POD.SVD'):
		if method == 'randomized':
			U,S,V = randomized_svd(Y,r,q,seed=seed)
		elif method == 'svd':
			U,S,V = svd(Y)
		else:
			U,S,V = tsqr_svd(Y)
	# Recover the physical, W-orthonormal modes from the transformed ones
	if W_sqrt is not None:
		U = vecmat(1/W_sqrt,U)
	# Return
	return U,S,V


## POD truncate method
@cr('POD.truncate')
def truncate(U:np.ndarray,S:np.ndarray,V:np.ndarray,r:float=1e-8):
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
	# Compute N using S
	N = int(r) if r >= 1 else compute_truncation_residual(S, r)
	
 	# Truncate
	# A column slice is not contiguous: return a copy, as the compiled version does
	Ur = U[:,:N].copy()
	Sr = S[:N]
	Vr = V[:N,:]
	# Return
	return Ur, Sr, Vr


## POD reconstruct method
@cr('POD.reconstruct')
def reconstruct(U:np.ndarray,S:np.ndarray,V:np.ndarray):
	r'''
	Reconstruct the snapshots from the POD matrices, possibly truncated.

	Args:
		U (np.ndarray): Spatial modes (M,K).
		S (np.ndarray): Singular values (K,).
		V (np.ndarray): Temporal coefficients (K,N).

	Returns:
		np.ndarray: Reconstructed snapshots U diag(S) V (M,N).
	'''
	# Compute X = U x S x VT
	return matmul(U,vecmat(S,V))
