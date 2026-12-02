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
from ..utils     import cr_nvtx as cr, cr_nvtx_block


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
		with cr_nvtx_block('DMD.temporal_mean'):
			#Compute temporal mean
			X_mean = temporal_mean(X)
			#Subtract temporal mean
			Y = subtract_mean(X, X_mean)
	else:
		Y = X

	# Snapshot pairs: a column slice is not contiguous, and the compiled routines need it
	with cr_nvtx_block('DMD.split_snapshots'):
		Y1 = p.ascontiguousarray(Y[:, :-1])
		Y2 = p.ascontiguousarray(Y[:, 1:])

	# Compute SVD: randomized, with r the number of modes as in POD, or TSQR and truncation
	with cr_nvtx_block('DMD.SVD'):
		U, S, VT = randomized_svd(Y1, int(r), q, seed=seed) if randomized else tsqr_svd(Y1)
	if not randomized:
		with cr_nvtx_block('DMD.truncate'):
			U, S, VT = truncate(U, S, VT, r)

	# Project A (Jacobian of the snapshots) into POD basis
	with cr_nvtx_block('DMD.linear_mapping'):
		aux1   = matmulp(transpose(U), Y2)
		aux2   = transpose(vecmat(1./S, VT))
		Atilde = matmul(aux1, aux2)

	# Eigendecomposition of Atilde: Eigenvectors given as complex matrix
	# NOTE: there is no implementation of eig in cupy yet
	with cr_nvtx_block('DMD.modes'):
		muReal, muImag, w = eigen(Atilde)
		muReal = cp.asarray(muReal) if type(Atilde) is cp.ndarray else muReal
		muImag = cp.asarray(muImag) if type(Atilde) is cp.ndarray else muImag
		w      = cp.asarray(w)      if type(Atilde) is cp.ndarray else w

		# Mode computation: matmul needs both matrices in the same dtype
		ZVS = matmul(matmul(Y2, transpose(VT)), diag(1/S))
		Phi = matmul(ZVS.astype(np.result_type(ZVS.dtype, w.dtype)), w)/(muReal + muImag*1J)

	# Amplitudes according to: Jovanovic et. al. 2014 DOI: 10.1063
	# matmul works on matrices, so the vector of amplitudes goes through it as one column
	with cr_nvtx_block('DMD.amplitudes'):
		Vand = vandermonde(muReal, muImag, muReal.shape[0], Y1.shape[1])
		P    = matmul(transpose(conj(w)), w)*conj(matmul(Vand, transpose(conj(Vand))))
		Pl   = cholesky(P)
		G    = matmul(diag(S), VT).astype(w.dtype)
		qa   = conj(diag(matmul(matmul(Vand, transpose(conj(G))), w)))
		bJov = matmul(inv(transpose(conj(Pl))), matmul(inv(Pl), qa.reshape(-1,1))).ravel() #Amplitudes according to Jovanovic 2014

	# Order modes and eigenvalues according to its amplitude
	with cr_nvtx_block('DMD.order'):
		muReal, muImag, Phi, bJov = _order_modes(muReal, muImag, Phi, bJov)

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
	Reconstruction of the DMD modes according to the Jovanovic method.

	The eigenvalues are raised to the power t, so t counts time steps from the
	first snapshot passed to run: t = (time - time[0])/dt, not the physical time.
	'''
	Vand = vandermondeTime(real, imag, real.shape[0], t)
	return matmul(Phi, matmul(diag(bJov), Vand)).real
