#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Multi-dataset POD. Python only: the work is done by the compiled
# vmmath routines, and both builds load this file.
#
# Last rev: 14/12/2026
from __future__ import print_function
import numpy as np

from ..utils.gpu import cp
from ..vmmath    import vecmat, temporal_mean, subtract_mean, multi_svd
from ..utils     import raiseError
from ..utils.cr  import cr_nvtx as cr, cr_nvtx_block


def _remove_means(X:list, mean:str='dataset') -> list:
	r'''
	Remove the temporal mean of a list of snapshot matrices.

	Args:
		X (list): snapshot matrices of size [ndims*nmesh,n_i] with the same rows.
		mean (str, optional): ``'dataset'`` (each dataset removes its own mean) or ``'global'`` (one mean over all the snapshots) (default: ``'dataset'``).

	Returns:
		list: the snapshot matrices without their mean.
	'''
	if mean == 'dataset':
		return [subtract_mean(Xi,temporal_mean(Xi)) for Xi in X]
	if mean == 'global':
		# Mean over all the snapshots: the means of the datasets weighted by their snapshots
		n      = sum(Xi.shape[1] for Xi in X)
		X_mean = sum(temporal_mean(Xi)*(Xi.shape[1]/n) for Xi in X)
		return [subtract_mean(Xi,X_mean.astype(Xi.dtype)) for Xi in X]
	raiseError(f'Mean <{mean}> must be dataset or global')


## POD run method for several datasets
@cr('POD.runMulti')
def runMulti(X:list, r:int, remove_mean:bool=True, mean:str='dataset', method:str='randomized', seed:int=-1, W:np.ndarray=None, **kwargs):
	r'''
	Run POD analysis of several datasets together, as if their snapshots were joined
	by columns, [X_1 ... X_k]. The datasets share the mesh (same rows) and the dtype.

	Args:
		X (list): data matrices of size [ndims*nmesh,n_i], one per dataset.
		r (int): as in run, how many modes to recover with the randomized methods ('common' with qr='randomized', 'randomized' and 'streaming'). The exact methods ('padding', 'gram' and 'common' with qr='exact') return every mode, so this option has no effect on them.
		remove_mean (bool, optional): whether or not to remove the mean flow (default: ``True``).
		mean (str, optional): ``'dataset'`` (each dataset removes its own mean) or ``'global'`` (one mean over all the snapshots). No effect when remove_mean=False (default: ``'dataset'``).
		method (str, optional): how to compute the SVD of the joined data (default: ``'randomized'``):

			* ``'padding'``: TSQR of the joined matrix, with zero rows when it is wider than tall. Exact, but builds a copy of all the data.
			* ``'gram'``: eigendecomposition of the Gram matrix of all the snapshots. Exact except for the singular values below sqrt(eps) times the largest (about 1e-8 in double, 3e-4 in single precision), which are dropped; the modes close to that limit lose accuracy.
			* ``'common'``: common base of the QR of each dataset (exact or randomized, see qr).
			* ``'randomized'``: randomized range of all the datasets together, with power iterations.
			* ``'streaming'``: streaming randomized QR, one dataset after another.
		seed (int, optional): seed for reproducibility of randomized operations; -1 picks a random one (default: ``-1``).
		W (np.ndarray, optional): Local rows of the diagonal of the inner product weight matrix (M,); no weighting when None (default: ``None``).
		**kwargs: method specific options: q (int) power iterations and osampl (int) oversampling of 'common', 'randomized' and 'streaming' (default: ``3`` and ``10``); qr (str) QR of each dataset in 'common', ``'exact'`` or ``'randomized'`` (default: ``'exact'``).

	Returns:
		tuple[np.ndarray, np.ndarray, list]: POD spatial modes (left singular vectors, W-orthonormal (U^T W U = I) when W is given), singular values and the temporal coefficients (right singular vectors) of each dataset.
	'''
	# Remove the mean flow
	if remove_mean:
		with cr_nvtx_block('POD.temporal_mean'):
			Y = _remove_means(X,mean)
	else:
		Y = X
	# Energy norm: scale the data by the square root of the diagonal of W
	cnp    = cp if type(X[0]) is cp.ndarray else np
	W_sqrt = None if W is None else cnp.sqrt(W)
	if W_sqrt is not None:
		Y = [vecmat(W_sqrt,Yi) for Yi in Y]
	# Compute SVD
	with cr_nvtx_block('POD.SVD'):
		U,S,V = multi_svd(Y,r,method=method,seed=seed,**kwargs)
	# Recover the physical, W-orthonormal modes from the transformed ones
	if W_sqrt is not None:
		U = vecmat(1/W_sqrt,U)
	# Return
	return U,S,V
