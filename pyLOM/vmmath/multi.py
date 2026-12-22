#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# QR and SVD of several snapshot matrices joined by columns, shared by the
# multi-dataset POD and DMD (runMulti).
#
# Last rev: 01/12/2026
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from .maths      import matmul, matmulp, dagger
from .qr         import tsqr, init_qr_streaming, update_qr_streaming
from .svd        import svd, tsqr_svd, randomized_svd
from ..utils     import cr_nvtx as cr, raiseError, mpi_bcast


QR_METHODS  = ('common','randomized','streaming')
SVD_METHODS = ('padding','gram') + QR_METHODS
KWARGS      = ('q','osampl','qr')


def _check(X, kwargs):
	'''
	Check the datasets and the options, and return q, osampl and qr.
	'''
	# The datasets are joined column by column, so they must share the mesh (same rows)
	# and the precision (same dtype)
	for ii, Xi in enumerate(X):
		if Xi.shape[0] != X[0].shape[0]:
			raiseError(f'Dataset <{ii}> has {Xi.shape[0]} rows but dataset <0> has {X[0].shape[0]}')
		if Xi.dtype != X[0].dtype:
			raiseError(f'Dataset <{ii}> is {Xi.dtype} but dataset <0> is {X[0].dtype}')
	# A misspelt option would be silently ignored
	for key in kwargs:
		if key not in KWARGS:
			raiseError(f'Option <{key}> is not one of {KWARGS}')
	qr = kwargs.get('qr','exact')
	if qr not in ('exact','randomized'):
		raiseError(f'QR <{qr}> must be exact or randomized')
	return kwargs.get('q',3), kwargs.get('osampl',10), qr

def _split(A, X):
	'''
	Split the columns of A as the datasets in X.
	'''
	p, out, off = (cp if type(A) is cp.ndarray else np), [], 0
	for Xi in X:
		out.append(p.ascontiguousarray(A[:,off:off+Xi.shape[1]]))
		off += Xi.shape[1]
	return out

def _project(Q, X):
	'''
	Projection of every dataset on the orthonormal base Q, B_i = Q^H X_i.
	'''
	Qt = dagger(Q) # conjugate transpose, the transpose for real data
	return [matmulp(Qt,Xi) for Xi in X]

def _common(X, r, q, osampl, seed, qr):
	'''
	Common base of the QR of each dataset.
	'''
	p = cp if type(X[0]) is cp.ndarray else np
	# [X_1 ... X_k] has the same left singular vectors and values as [U_1 S_1 ... U_k S_k],
	# the modes of each dataset weighted by their singular values
	W = []
	for Xi in X:
		Ui, Si, _ = tsqr_svd(Xi) if qr == 'exact' else randomized_svd(Xi,r+osampl,q,seed=seed)
		W.append(Ui*Si)
	Q, _ = tsqr(p.ascontiguousarray(p.hstack(W)))
	return Q, _project(Q,X)

def _randomized(X, r, q, osampl, seed):
	'''
	Randomized range of all the datasets together, with power iterations.
	'''
	p = cp if type(X[0]) is cp.ndarray else np
	# Sketch Y = [X_1 ... X_k] Omega = sum_i X_i Omega_i. Every rank draws the same Omega
	# (the seed comes from rank 0), and each dataset its own block of it: the seed is
	# offset by the columns of the datasets before it, as in update_qr_streaming
	Y, off = 0., 0
	for Xi in X:
		Om  = p.asarray(np.random.default_rng(seed+off).random((Xi.shape[1],r+osampl)),dtype=Xi.dtype)
		Y   = Y + matmul(Xi,Om)
		off += Xi.shape[1]
	# Power iterations over every dataset: Y = sum_i X_i X_i^H Q
	for _ in range(q):
		Q, _ = tsqr(Y)
		Y    = 0.
		for Xi in X:
			Y = Y + matmul(Xi,matmulp(dagger(Xi),Q))
	Q, _ = tsqr(Y)
	return Q, _project(Q,X)

def _streaming(X, r, q, osampl, seed):
	'''
	Streaming randomized QR, one dataset after another.
	'''
	Q, B = init_qr_streaming(X[0],r+osampl,q,seed)
	for Xi in X[1:]:
		Q, B = update_qr_streaming(Xi,Q,B,r+osampl,q,seed)
	# B already holds the projection of every dataset, column by column
	return Q, _split(B,X)

def _qr(X, r, method, seed, q, osampl, qr):
	'''
	Dispatch multi_qr once the options are checked.
	'''
	# seed=-1 picks a random seed: rank 0 picks it and broadcasts it, so every rank
	# draws the same random matrices
	seed = mpi_bcast(np.random.default_rng().integers(2**30)) if seed < 0 else seed
	if method == 'common':
		return _common(X,int(r),q,osampl,seed,qr)
	if method == 'randomized':
		return _randomized(X,int(r),q,osampl,seed)
	if method == 'streaming':
		return _streaming(X,int(r),q,osampl,seed)
	raiseError(f'Method <{method}> is not one of {QR_METHODS}')

@cr('math.multi_qr')
def multi_qr(X, r, method='randomized', seed=-1, **kwargs):
	r'''
	Orthonormal base Q of the snapshot matrices in X joined by columns, [X_1 ... X_k],
	and the projection of each dataset on it, B_i = Q^H X_i, so that X_i = Q B_i.

	Args:
		X (list): snapshot matrices (M,N_i) with the same rows and dtype, rows split over the processors.
		r (int): target number of modes. The randomized QR keep r + osampl columns.
		method (str, optional): 'common' (common base of the QR of each dataset), 'randomized' (randomized range of all the datasets) or 'streaming' (streaming randomized QR) (default: ``'randomized'``).
		seed (int, optional): seed of the random matrices; -1 picks a random one (default: ``-1``).
		**kwargs: q (int) power iterations and osampl (int) oversampling (default: ``3`` and ``10``); qr (str) QR of each dataset in method 'common', 'exact' or 'randomized' (default: ``'exact'``).

	Returns:
		tuple[np.ndarray, list]: Q (M,R) and a list with B (R,N_i) for each dataset.
	'''
	q, osampl, qr = _check(X,kwargs)
	return _qr(X,r,method,seed,q,osampl,qr)

def _padding(X):
	'''
	TSQR of the joined matrix.
	'''
	p = cp if type(X[0]) is cp.ndarray else np
	m = X[0].shape[0]
	n = sum(Xi.shape[1] for Xi in X)
	# TSQR needs at least as many rows as columns on every rank: a wider block gets
	# zero rows, which leave S and V unchanged and give zero rows of U, cut off after
	Y = p.zeros((max(m,n),n),dtype=X[0].dtype)
	off = 0
	for Xi in X:
		Y[:m,off:off+Xi.shape[1]] = Xi
		off += Xi.shape[1]
	U, S, VT = tsqr_svd(Y)
	return p.ascontiguousarray(U[:m]), S, VT

def _gram(X):
	'''
	Eigendecomposition of the Gram matrix [X_i^H X_j].
	'''
	p = cp if type(X[0]) is cp.ndarray else np
	k = len(X)
	# The Gram matrix is symmetric: one product (and one allreduce) per pair i <= j
	G = [[None]*k for _ in range(k)]
	for ii in range(k):
		Xt = dagger(X[ii])
		for jj in range(ii,k):
			G[ii][jj] = matmulp(Xt,X[jj])
			G[jj][ii] = p.conj(G[ii][jj].T) # Hermitian
	G = p.vstack([p.hstack(row) for row in G])
	lam, W = p.linalg.eigh(G)
	# The singular values are the square roots of the eigenvalues, in decreasing order.
	# The Gram matrix squares them, so the ones below sqrt(eps) S[0] have no correct
	# digits left: they are dropped (and U would divide by them)
	idx = p.argsort(lam)[::-1]
	S   = p.sqrt(p.maximum(lam[idx],0.))
	keep = idx[S > S[0]*np.sqrt(np.finfo(X[0].dtype).eps)]
	S, W = S[:keep.shape[0]], W[:,keep]
	# U = sum_i X_i W_i S^-1, with W_i the rows of W for dataset i
	U, off = 0., 0
	for Xi in X:
		U   = U + matmul(Xi,p.ascontiguousarray(W[off:off+Xi.shape[1]]))
		off += Xi.shape[1]
	U, VT = U/S, p.conj(W.T) # W^H
	# Same sign convention as svd: the entry of largest magnitude of each row of VT is made real
	# and positive (a sign for real data, a phase for complex data) and U takes the inverse factor
	sg = p.sign(VT[p.arange(VT.shape[0]),p.argmax(p.abs(VT),axis=1)])
	return p.ascontiguousarray(U*sg[None,:]), S, p.ascontiguousarray(VT*p.conj(sg)[:,None])

@cr('math.multi_svd')
def multi_svd(X, r, method='randomized', seed=-1, **kwargs):
	r'''
	SVD of the snapshot matrices in X joined by columns, [X_1 ... X_k]. Only
	method='padding' builds the joined matrix.

	Args:
		X (list): snapshot matrices (M,N_i) with the same rows and dtype, rows split over the processors.
		r (int): number of modes of the randomized methods ('common' with qr='randomized', 'randomized' and 'streaming'). The exact methods return every mode.
		method (str, optional): 'padding' (TSQR of the joined matrix), 'gram' (Gram matrix), or one of the methods of multi_qr followed by the SVD of the projections: 'common', 'randomized' or 'streaming' (default: ``'randomized'``).
		seed (int, optional): seed of the random matrices; -1 picks a random one (default: ``-1``).
		**kwargs: options of multi_qr: q (int) power iterations and osampl (int) oversampling (default: ``3`` and ``10``); qr (str) QR of each dataset in method 'common', 'exact' or 'randomized' (default: ``'exact'``).

	Returns:
		tuple[np.ndarray, np.ndarray, list]: U (M,R), S (R) and a list with V^T (R,N_i) for each dataset.
	'''
	q, osampl, qr = _check(X,kwargs)
	if method == 'padding':
		U, S, VT = _padding(X)
	elif method == 'gram':
		U, S, VT = _gram(X)
	elif method in QR_METHODS:
		# SVD of [B_1 ... B_k] = U_B S V^T, so that [X_1 ... X_k] = (Q U_B) S V^T
		Q, B = _qr(X,r,method,seed,q,osampl,qr)
		p    = cp if type(Q) is cp.ndarray else np
		Ub, S, VT = svd(p.hstack(B))
		U    = matmul(Q,Ub)
	else:
		raiseError(f'Method <{method}> is not one of {SVD_METHODS}')
	# The randomized methods keep r of their r + osampl modes. Truncating after the SVD
	# keeps the r leading modes, a better base than the first r columns of Q
	if method in ('randomized','streaming') or (method == 'common' and qr == 'randomized'):
		p = cp if type(U) is cp.ndarray else np
		U, S, VT = p.ascontiguousarray(U[:,:int(r)]), S[:int(r)], VT[:int(r)]
	return U, S, _split(VT,X)
