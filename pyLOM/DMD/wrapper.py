#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Python interface for DMD.
#
# Last rev: 30/09/2021
from __future__ import print_function

import numpy as np

from ..utils.gpu import cp
from ..vmmath    import vecmat, matmul, matmulp, temporal_mean, subtract_mean, tsqr_svd, randomized_svd, transpose, eigen, cholesky, diag, polar, vandermonde, conj, inv, vandermondeTime
from ..POD       import truncate
from ..utils     import cr_nvtx as cr, cr_start, cr_stop


def _order_modes(muReal, muImag, Phi, bJov):
	'''
    Order the modes according to its amplitude, forcing that in case of a conjugate eigenvalue, the positive part always is the first one
	'''
	cnp    = cp if type(muReal) is cp.ndarray else np
	# NOTE: vmmath's flip() is not implemented; reversed slicing is equivalent
	idx    = cnp.abs(bJov).argsort()[::-1]
	muReal = muReal[idx]
	muImag = muImag[idx]
	Phi    = transpose(transpose(Phi)[idx])
	bJov   = bJov[idx]
	p = False
	for ii in range(muImag.shape[0]):
		if p == True:
			p = False
			continue
		iimag = muImag[ii]
		if iimag < 0:
			muImag[ii]        =  muImag[ii+1]
			muImag[ii+1]      = -muImag[ii]
			bJov.imag[ii]     =  bJov.imag[ii+1]
			bJov.imag[ii+1]   = -bJov.imag[ii]
			Phi.imag[:,ii]    =  Phi.imag[:,ii+1]
			Phi.imag[:,ii+1]  = -Phi.imag[:,ii+1]
			p = True
			continue
		if iimag > 0:
			p = True
			continue
	return muReal, muImag, Phi, bJov

@cr('DMD.run')
def run(X, r, remove_mean=True, randomized=False, q=3, seed=-1):
	'''
	DMD analysis of snapshot matrix X

	Args:
		X (np.ndarray): data matrix (ndims*nmesh, n_temp_snapshots).
		r (float): truncation of the POD basis: number of modes if r >= 1, target residual if 0 < r < 1, energy fraction if r < 0. With randomized=True, r is the number of modes, as in POD.
		remove_mean (bool, optional): whether or not to remove the mean flow (default: ``True``).
		randomized (bool, optional): compute the POD basis with a randomized SVD (default: ``False``).
		q (int, optional): number of power iterations of the randomized SVD. This option has no effect when randomized=False (default: ``3``).
		seed (int, optional): seed for reproducibility of randomized operations. This option has no effect when randomized=False (default: ``-1``).

	Returns:
		- muReal:   Real part of the eigenvalues
		- muImag:   Imaginary part of the eigenvalues
		- Phi:      DMD Modes
		- bJov:     Amplitude of the DMD modes
	'''
	p = cp if type(X) is cp.ndarray else np
	# Remove temporal mean or not, depending on the user choice
	if remove_mean:
		cr_start('DMD.temporal_mean',0)
		#Compute temporal mean
		X_mean = temporal_mean(X)
		#Subtract temporal mean
		Y = subtract_mean(X, X_mean)
		cr_stop('DMD.temporal_mean',0)
	else:
		Y = X

	# Snapshot pairs: a column slice is not contiguous, and the compiled routines need it
	cr_start('DMD.split_snapshots',0)
	Y1 = p.ascontiguousarray(Y[:, :-1])
	Y2 = p.ascontiguousarray(Y[:, 1:])
	cr_stop('DMD.split_snapshots',0)

	# Compute SVD: randomized, with r the number of modes as in POD, or TSQR and truncation
	cr_start('DMD.SVD',0)
	U, S, VT = randomized_svd(Y1, int(r), q, seed=seed) if randomized else tsqr_svd(Y1)
	cr_stop('DMD.SVD',0)
	if not randomized:
		cr_start('DMD.truncate', 0)
		U, S, VT = truncate(U, S, VT, r)
		cr_stop('DMD.truncate', 0)

	# Project A (Jacobian of the snapshots) into POD basis
	cr_start('DMD.linear_mapping',0)
	aux1   = matmulp(transpose(U), Y2)
	aux2   = transpose(vecmat(1./S, VT))
	Atilde = matmul(aux1, aux2)
	cr_stop('DMD.linear_mapping',0)

	# Eigendecomposition of Atilde: Eigenvectors given as complex matrix
	# NOTE: there is no implementation of eig in cupy yet
	cr_start('DMD.modes',0)
	muReal, muImag, w = eigen(Atilde)
	muReal = cp.asarray(muReal) if type(Atilde) is cp.ndarray else muReal
	muImag = cp.asarray(muImag) if type(Atilde) is cp.ndarray else muImag
	w      = cp.asarray(w)      if type(Atilde) is cp.ndarray else w

	# Mode computation: matmul needs both matrices in the same dtype
	ZVS = matmul(matmul(Y2, transpose(VT)), diag(1/S))
	Phi = matmul(ZVS.astype(np.result_type(ZVS.dtype, w.dtype)), w)/(muReal + muImag*1J)
	cr_stop('DMD.modes',0)

	# Amplitudes according to: Jovanovic et. al. 2014 DOI: 10.1063
	# matmul works on matrices, so the vector of amplitudes goes through it as one column
	cr_start('DMD.amplitudes',0)
	Vand = vandermonde(muReal, muImag, muReal.shape[0], Y1.shape[1])
	P    = matmul(transpose(conj(w)), w)*conj(matmul(Vand, transpose(conj(Vand))))
	Pl   = cholesky(P)
	G    = matmul(diag(S), VT).astype(w.dtype)
	qa   = conj(diag(matmul(matmul(Vand, transpose(conj(G))), w)))
	bJov = matmul(inv(transpose(conj(Pl))), matmul(inv(Pl), qa.reshape(-1,1))).ravel() #Amplitudes according to Jovanovic 2014
	cr_stop('DMD.amplitudes',0)

	# Order modes and eigenvalues according to its amplitude
	cr_start('DMD.order',0)
	muReal, muImag, Phi, bJov = _order_modes(muReal, muImag, Phi, bJov)
	cr_stop('DMD.order',0)

	return muReal, muImag, Phi, bJov

@cr('DMD.frequency_damping')
def frequency_damping(real, imag, dt):
	'''
	Computation of the damping ratio and the frequency of each mode
	'''
	p = cp if type(real) is cp.ndarray else np
	mod, arg = polar(real, imag) #Create vmmath/complex.c?
	# Computation of the damping ratio of the mode
	delta = p.log(mod)/dt
	# Computation of the frequency of the mode
	omega = arg/dt
	return delta, omega

@cr('DMD.mode_computation')
def mode_computation(X, V, S, W):
	'''
	Computation of DMD Modes
	'''
	p = cp if type(X) is cp.ndarray else np
	return  matmul(matmul(matmul(X, transpose(V)), diag(1/S)), p.abs(W))

@cr('DMD.reconstruction_jovanovic')
def reconstruction_jovanovic(Phi, real, imag, t, bJov):
	'''
    Reconstruction of the DMD modes according to the Jovanovic method
	'''
	Vand = vandermondeTime(real, imag, real.shape[0], t)
	return matmul(Phi, matmul(diag(bJov), Vand)).real
