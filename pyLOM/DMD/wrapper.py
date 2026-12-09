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
from ..vmmath    import vecmat, matmul, matmulp, temporal_mean, subtract_mean, svd, tsqr_svd, randomized_svd, transpose, eigen, cholesky, diag, polar, vandermonde, conj, inv, vandermondeTime
from ..POD       import truncate
from ..utils     import cr_nvtx as cr, cr_nvtx_block, check_svd_method


def _order_modes(muReal, muImag, Phi, bJov):
	'''
	Order the modes according to its amplitude, forcing that in case of a
	conjugate eigenvalue, the positive part always is the first one.

	Args:
		muReal : Array of the real part of the eigenvalues.
		muImag : Array of the imaginary part of the eigenvalues.
		Phi : DMD modes.
		bJov : Amplitudes of the DMD modes.

	Returns:
		[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

			-muReal : Array of the real part of the eigenvalues.
			-muImag : Array of the imaginary part of the eigenvalues.
			-Phi : DMD modes.
			-bJov : Amplitudes of the DMD modes.

	'''
	cnp    = cp if type(muReal) is cp.ndarray else np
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
<<<<<<< HEAD
def run(X, r, remove_mean = True):
	'''
	DMD analysis of snapshot matrix X.

	Args:
		X (np.ndarray) : Size = [ndims*nmesh,n_temp_snapshots] data matrix.
		r : Truncation parameter of the SVD.
		remove_mean (bool, optional) : whether or not to remove the mean flow.

	Returns:
		[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
			- Phi:      DMD Modes
			- muReal:   Real part of the eigenvalues
			- muImag:   Imaginary part of the eigenvalues
			- b:        Amplitude of the DMD modes
=======
def run(X, r, remove_mean=True, method='tsqr_svd', q=3, seed=-1):
	r'''
	Dynamic mode decomposition of a snapshot matrix.

	The rows of X (points times components) are distributed over the MPI ranks;
	the snapshots are the columns, equispaced in time. The amplitudes follow
	Jovanovic, M. R., Schmid, P. J. and Nichols, J. W. (2014), Sparsity-promoting
	dynamic mode decomposition, Phys. Fluids, 26, 024103, doi: 10.1063/1.4863670.
	The modes are sorted by decreasing amplitude, with the positive frequency of
	each conjugate pair first.

	Args:
		X (np.ndarray): Local rows of the snapshot matrix (M,N).
		r (float): Truncation of the POD basis: the number of modes if r >= 1, the target residual if 0 < r < 1, and the energy fraction abs(r) if r < 0. With method='randomized' it is the number of modes.
		remove_mean (bool, optional): Subtract the temporal mean before the decomposition (default: ``True``).
		method (str, optional): SVD algorithm of the POD basis of the first N-1 snapshots, as in POD.run: ``'tsqr_svd'`` (at least N-1 rows on each rank with rows), ``'svd'`` (serial only, any shape, e.g. a wide latent space) or ``'randomized'`` (at least r rows on each rank with rows). Not the same option as the method of runMulti (default: ``'tsqr_svd'``).
		q (int, optional): Number of power iterations of the randomized SVD (default: ``3``).
		seed (int, optional): Seed of the random sketch; -1 picks a random seed. Only used with method='randomized' (default: ``-1``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Real part of the eigenvalues muReal (K,), imaginary part muImag (K,), local rows of the modes Phi (M,K) and amplitudes bJov (K,).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	# The SVD is on the first N-1 snapshots
	check_svd_method(method,X.shape[0],X.shape[1]-1,int(r),caller='DMD.run')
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

	# Compute SVD: randomized, with r the number of modes as in POD, or TSQR or LAPACK SVD and truncation
	with cr_nvtx_block('DMD.SVD'):
		if method == 'randomized':
			U, S, VT = randomized_svd(Y1, int(r), q, seed=seed)
		elif method == 'svd':
			U, S, VT = svd(Y1)
		else:
			U, S, VT = tsqr_svd(Y1)
	if not method == 'randomized':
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
def frequency_damping(muReal, muImag, dt):
	r'''
	Growth rate and angular frequency of the DMD modes.

	Args:
		muReal (np.ndarray): Real part of the eigenvalues (K,).
		muImag (np.ndarray): Imaginary part of the eigenvalues (K,).
		dt (float): Time step between snapshots.

	Returns:
		tuple[np.ndarray, np.ndarray]: Growth rate delta = log(abs(mu))/dt and angular frequency omega = arg(mu)/dt.
	'''
<<<<<<< HEAD
	Computation of the damping ratio and the frequency of each mode.

	Args:
		- real:		Real part of the eigenvalues.
		- imag:		Imaginary part of the eigenvalues.
		- dt:		Time interval

	Returns:
		[np.ndarray, np.ndarray]:
			- delta:	Damping ratio of the modes.
			- omega:	Frequency of the modes.
	'''
	p = cp if type(real) is cp.ndarray else np
	mod, arg = polar(real, imag) #Create vmmath/complex.c?
=======
	p = cp if type(muReal) is cp.ndarray else np
	mod, arg = polar(muReal, muImag) #Create vmmath/complex.c?
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	# Computation of the damping ratio of the mode
	delta = p.log(mod)/dt
	# Computation of the frequency of the mode
	omega = arg/dt
	return delta, omega

@cr('DMD.mode_computation')
def mode_computation(X, V, S, W):
	r'''
	DMD modes from the POD of the snapshots and the eigenvectors of the reduced operator.

	Computes X VT^T diag(1/S) W. It is not exported and not used by :func:`run`, which also divides by the eigenvalues (exact DMD).

	Args:
		X (np.ndarray): Local rows of the shifted snapshots (M,N).
		V (np.ndarray): Temporal coefficients of the POD, VT (K,N).
		S (np.ndarray): Singular values (K,).
		W (np.ndarray): Eigenvectors of the reduced operator (K,K).

	Returns:
		np.ndarray: Local rows of the modes (M,K).
	'''
<<<<<<< HEAD
	Computation of DMD Modes.

	WARNING: abs may be a bug. The normalisation used is not consistent
	(cf. line 111).

	Args:
		X : Data_matrix. 
		V : Right singular vectors of X.
		S : Singular values of X.
		W : DMD modes in the reduced basis.

	Returns:
		np.ndarray:
			The DMD modes in the snapshot basis.
	'''
	p = cp if type(X) is cp.ndarray else np
	return  matmul(matmul(matmul(X, transpose(V)), diag(1/S)), p.abs(W))
=======
	XVS = matmul(matmul(X, transpose(V)), diag(1/S))
	return matmul(XVS.astype(np.result_type(XVS.dtype, W.dtype)), W)
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35

@cr('DMD.reconstruction_jovanovic')
def reconstruction_jovanovic(Phi, muReal, muImag, t, bJov):
	r'''
	Reconstruct the snapshots from the DMD modes, eigenvalues and amplitudes.

	The eigenvalues are raised to the power t, so t counts time steps from the
	first snapshot passed to run: t = (time - time[0])/dt, not the physical time.

	Args:
		Phi (np.ndarray): Local rows of the modes (M,K).
		muReal (np.ndarray): Real part of the eigenvalues (K,).
		muImag (np.ndarray): Imaginary part of the eigenvalues (K,).
		t (np.ndarray): Instants to reconstruct, in time steps (Nt,).
		bJov (np.ndarray): Amplitudes (K,).

	Returns:
		np.ndarray: Real part of the reconstructed snapshots (M,Nt).
	'''
<<<<<<< HEAD
	Reconstruction of the DMD modes according to the Jovanovic method.

	Args:
		- Phi:      DMD Modes.
		- real: 	Real part of the eigenvalues.
		- imag:     Imaginary part of the eigenvalues.
		- t:		Time instant.
		- bJov:     Amplitude of the DMD modes.

	Returns:
		np.ndarray:
			The reconstructed field.
	'''
	Vand = vandermondeTime(real, imag, real.shape[0], t)
=======
	Vand = vandermondeTime(muReal, muImag, muReal.shape[0], t)
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	return matmul(Phi, matmul(diag(bJov), Vand)).real
