#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Multi-dataset DMD. Python only: the work is done by the compiled
# vmmath routines, and both builds load this file.
#
# Last rev: 14/12/2026
from __future__ import print_function

import numpy as np

from ..utils.gpu import cp
from ..vmmath    import vecmat, matmul, matmulp, transpose, eigen, cholesky, diag, vandermonde, conj, inv, multi_svd, compute_truncation_residual
from ..POD.multi import _remove_means
from ..utils.cr  import cr_nvtx as cr, cr_nvtx_block


# Methods that compute the SVD with a randomized QR: r is their number of modes
RANDOMIZED = ('randomized','streaming')


def _order_modes(muReal, muImag, Phi, bJov):
	'''
	Order the modes by their amplitude over all the datasets, sqrt(sum_i |b_i|^2), forcing that in
	case of a conjugate eigenvalue, the positive part always is the first one (as DMD.run).
	'''
	cnp    = cp if type(muReal) is cp.ndarray else np
	amp    = cnp.sqrt(sum(cnp.abs(b)**2 for b in bJov))
	idx    = amp.argsort()[::-1]
	muReal = muReal[idx]
	muImag = muImag[idx]
	Phi    = transpose(transpose(Phi)[idx])
	bJov   = [b[idx] for b in bJov]
	p = False
	for ii in range(muImag.shape[0]):
		if p == True:
			p = False
			continue
		iimag = muImag[ii]
		if iimag < 0:
			muImag[ii]        =  muImag[ii+1]
			muImag[ii+1]      = -muImag[ii]
			for b in bJov:
				b.imag[ii]    =  b.imag[ii+1]
				b.imag[ii+1]  = -b.imag[ii]
			Phi.imag[:,ii]    =  Phi.imag[:,ii+1]
			Phi.imag[:,ii+1]  = -Phi.imag[:,ii+1]
			p = True
			continue
		if iimag > 0:
			p = True
			continue
	return muReal, muImag, Phi, bJov


## DMD run method for several datasets
@cr('DMD.runMulti')
def runMulti(X:list, r:float, remove_mean:bool=False, mean:str='dataset', method:str='randomized', seed:int=-1, W:np.ndarray=None, **kwargs):
	r'''
	DMD analysis of several datasets together. Every dataset is a time series of its own: the
	snapshot pairs are taken inside each dataset, never across two of them, and all the datasets
	share one linear operator, so one set of eigenvalues and modes. Each dataset gets its own
	amplitudes. The datasets share the mesh (same rows) and the dtype.

	Args:
		X (list): data matrices of size [ndims*nmesh,n_i], one per dataset, with the same time step.
		r (float): as in run: with the exact methods ('padding', 'gram' and 'common' with qr='exact'), truncation of the POD basis: number of modes if r >= 1, target residual if 0 < r < 1, fraction abs(r) of the cumulative sum of the singular values if -1 <= r < 0. With the randomized methods ('common' with qr='randomized', 'randomized' and 'streaming'), the number of modes, as in POD.
		remove_mean (bool, optional): Subtract the temporal mean before the decomposition. Kept by default, as in run: the mean is then the mode of zero frequency, while removing it reduces DMD to a temporal discrete Fourier transform (default: ``False``).
		mean (str, optional): ``'dataset'`` (each dataset removes its own mean) or ``'global'`` (one mean over all the snapshots). No effect when remove_mean=False (default: ``'dataset'``).
		method (str, optional): how to compute the SVD of the joined snapshots, as in POD.runMulti: ``'padding'``, ``'gram'``, ``'common'``, ``'randomized'`` or ``'streaming'`` (default: ``'randomized'``).
		seed (int, optional): seed for reproducibility of randomized operations; -1 picks a random one (default: ``-1``).
		W (np.ndarray, optional): Local rows of the diagonal of the inner product weight matrix (M,); no weighting when None (default: ``None``).
		**kwargs: method specific options, as in POD.runMulti: q (int) power iterations and osampl (int) oversampling (default: ``3`` and ``10``); qr (str) QR of each dataset in 'common', ``'exact'`` or ``'randomized'`` (default: ``'exact'``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray, list]: Real part of the eigenvalues, imaginary part of the eigenvalues, DMD modes, and a list with the amplitude of the DMD modes in each dataset.
	'''
	p = cp if type(X[0]) is cp.ndarray else np
	# Remove temporal mean or not, depending on the user choice
	if remove_mean:
		with cr_nvtx_block('DMD.temporal_mean'):
			X = _remove_means(X,mean)

	# Energy norm: scale the data by the square root of the diagonal of W
	W_sqrt = None if W is None else p.sqrt(W)
	if W_sqrt is not None:
		X = [vecmat(W_sqrt,Xi) for Xi in X]

	# Snapshot pairs inside each dataset: a column slice is not contiguous, and the compiled routines need it
	with cr_nvtx_block('DMD.split_snapshots'):
		Y1 = [p.ascontiguousarray(Xi[:, :-1]) for Xi in X]
		Y2 = [p.ascontiguousarray(Xi[:, 1:])  for Xi in X]

	# SVD of [Y1_1 ... Y1_k]: the randomized methods return r modes, the exact ones are truncated as in run
	with cr_nvtx_block('DMD.SVD'):
		U, S, VT = multi_svd(Y1,r,method=method,seed=seed,**kwargs)
	if not (method in RANDOMIZED or (method == 'common' and kwargs.get('qr','exact') == 'randomized')):
		with cr_nvtx_block('DMD.truncate'):
			N  = int(r) if r >= 1 else compute_truncation_residual(S, r)
			U  = p.ascontiguousarray(U[:,:N])
			S  = S[:N]
			VT = [p.ascontiguousarray(V[:N]) for V in VT]

	# Project A (Jacobian of the snapshots) into POD basis. The joined matrix gives
	# [Y2_1 ... Y2_k] V S^-1 = sum_i Y2_i V_i S^-1, so no dataset is joined
	with cr_nvtx_block('DMD.linear_mapping'):
		ZV = 0.
		for Y2i, Vi in zip(Y2,VT):
			ZV = ZV + matmul(Y2i, transpose(Vi))
		ZVS    = ZV/S
		Atilde = matmulp(transpose(U), ZVS)

	# Eigendecomposition of Atilde: Eigenvectors given as complex matrix
	# NOTE: there is no implementation of eig in cupy yet
	with cr_nvtx_block('DMD.modes'):
		muReal, muImag, w = eigen(Atilde)
		muReal = cp.asarray(muReal) if type(Atilde) is cp.ndarray else muReal
		muImag = cp.asarray(muImag) if type(Atilde) is cp.ndarray else muImag
		w      = cp.asarray(w)      if type(Atilde) is cp.ndarray else w
		# Mode computation: matmul needs both matrices in the same dtype
		Phi = matmul(ZVS.astype(np.result_type(ZVS.dtype, w.dtype)), w)/(muReal + muImag*1J)
		# Recover the physical modes from the transformed ones
		if W_sqrt is not None:
			Phi = vecmat((1/W_sqrt).astype(Phi.dtype),Phi)

	# Amplitudes according to: Jovanovic et. al. 2014 DOI: 10.1063, for each dataset with
	# its own time steps (Vandermonde matrix) and its own coefficients G_i = S V_i
	# matmul works on matrices, so the vector of amplitudes goes through it as one column
	with cr_nvtx_block('DMD.amplitudes'):
		wHw  = matmul(transpose(conj(w)), w)
		bJov = []
		for Vi in VT:
			Vand = vandermonde(muReal, muImag, muReal.shape[0], Vi.shape[1])
			P    = wHw*conj(matmul(Vand, transpose(conj(Vand))))
			Pl   = cholesky(P)
			G    = matmul(diag(S), Vi).astype(w.dtype)
			qa   = conj(diag(matmul(matmul(Vand, transpose(conj(G))), w)))
			bJov.append(matmul(inv(transpose(conj(Pl))), matmul(inv(Pl), qa.reshape(-1,1))).ravel())

	# Order modes and eigenvalues according to their amplitude over all the datasets
	with cr_nvtx_block('DMD.order'):
		muReal, muImag, Phi, bJov = _order_modes(muReal, muImag, Phi, bJov)

	return muReal, muImag, Phi, bJov
