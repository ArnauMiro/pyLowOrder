#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Python interface for PCA.
#
# Last rev: 15/12/2026
import numpy as np ## Only for documentation

from ..POD       import run as podrun
from ..vmmath    import vecmat
from ..utils.cr  import cr_nvtx as cr

@cr('PCA.run')
def run(X:np.ndarray, divide_variance:str='std', method:str='tsqr_svd', r:int=1, q:int=3, seed:int=-1, W:np.ndarray=None):
	r'''
	Principal component analysis of a data matrix, through the POD.

	The temporal mean is always removed. The rows (features) of X are
	distributed over the MPI ranks; the samples are the columns.

	Args:
		X (np.ndarray): Local rows of the data matrix (M,N).
		divide_variance (str, optional): Scaling of each row after removing the mean: ``'none'`` (covariance PCA), ``'std'`` (divide by its standard deviation, correlation PCA, every row with unit variance) or ``'var'`` (divide by its variance) (default: ``'std'``).
		method (str, optional): SVD algorithm, as in POD.run: ``'tsqr_svd'``, ``'svd'`` (serial only) or ``'randomized'`` (default: ``'tsqr_svd'``).
		r (int, optional): Number of components of the randomized SVD (default: ``1``).
		q (int, optional): Number of power iterations of the randomized SVD (default: ``3``).
		seed (int, optional): Seed of the random sketch; -1 picks a random seed. Only used with method='randomized' (default: ``-1``).
		W (np.ndarray, optional): Local rows of the diagonal of the inner product weight matrix (M,); no weighting when None (default: ``None``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of the components (M,K), W-orthonormal (C^T W C = I) when W is given, and scores of each sample (N,K).
	'''

	U,S,V = podrun(X, remove_mean=True, divide_variance=divide_variance, method=method, r=r, q=q, seed=seed, W=W)

	return U, vecmat(S,V).T