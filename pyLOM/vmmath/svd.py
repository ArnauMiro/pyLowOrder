#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - SVD.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from .maths      import matmul
from .qr         import tsqr, randomized_qr
from ..utils     import cr_nvtx as cr


def svd_sign(U,VT):
	r'''
	Apply the sign convention of the SVD.

	The entry of largest magnitude of each row of VT is made real and positive (a
	sign for real data, a phase for complex data) and the matching column of U
	gets the inverse factor, so U S VT does not change. Without it the signs depend
	on the LAPACK build. VT is the same on every rank, so all of them change the
	same modes. The compiled version follows the same rule.

	Args:
		U (np.ndarray): Left singular vectors (M,K).
		VT (np.ndarray): Right singular vectors, transposed (K,N).

	Returns:
		tuple[np.ndarray, np.ndarray]: U and VT with the convention applied.
	'''
<<<<<<< HEAD
	Single value decomposition (SVD) using numpy or cupy.

	Args:
		A (np.ndarray or cp.ndarray) : Matrix of shape (m,n).

	Returns:
		[np.ndarray of cp.ndarray, np.ndarray of cp.ndarray, np.ndarray of cp.ndarray]:

			-U(m,n)   are the POD modes.
			-S(n)     are the singular values.
			-V(n,n)   are the right singular vectors.

=======
	p   = cp if type(VT) is cp.ndarray else np
	j   = p.argmax(p.abs(VT),axis=1)
	ph  = VT[p.arange(VT.shape[0]),j]
	ph  = ph/p.abs(ph)
	return U*ph[None,:], VT*p.conj(ph)[:,None]

@cr('math.svd')
def svd(A,do_copy=True):
	r'''
	Thin singular value decomposition A = U S VT.

	The signs follow svd_sign.

	Args:
		A (np.ndarray): Matrix A (M,N).
		do_copy (bool, optional): Whether to factorize a copy of A, so A is not overwritten. The numpy and cupy SVD never overwrite A, so in this build it changes nothing (default: ``True``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Left singular vectors U (M,K), singular values S (K,) and right singular vectors VT (K,N), with K = min(M,N).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	p = cp if type(A) is cp.ndarray else np
	U, S, VT = p.linalg.svd(A,full_matrices=False)
	U, VT    = svd_sign(U,VT)
	return U, S, VT

@cr('math.tsqr_svd')
def tsqr_svd(Ai):
	r'''
	Parallel singular value decomposition of a tall and skinny matrix.

	The rows of A are distributed over the MPI ranks. A TSQR factorization
	(Demmel et al., 2012, doi: 10.1137/080731992) is followed by the SVD of R
	(Algorithm 2 of Sayadi and Schmid, 2016).

	Args:
<<<<<<< HEAD
		Ai (np.ndarray or cp.ndarray) : Data matrix of shape (m,n) dispersed on each processor.

	Returns:
		[np.ndarray of cp.ndarray, np.ndarray of cp.ndarray, np.ndarray of cp.ndarray]:

			- Ui(m,n)  POD modes dispersed on each processor (must come preallocated).
			- S(n)     singular values.
			- VT(n,n)  right singular vectors (transposed).

=======
		Ai (np.ndarray): Local rows of matrix A (Mi,N), with Mi >= N or Mi = 0 on every rank.

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Local rows of the left singular vectors U (Mi,N), singular values S (N,) and right singular vectors VT (N,N), the last two the same on every rank.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	# QR factorization on A
	Qi,R = tsqr(Ai)

	# Algorithm 2 from Sayadi and Schmid (2016) - Ui, S and VT
	# At this point we have R and Qi scattered on the processors
	# Call SVD routine
	Ur, S, V = svd(R)
	# Compute Ui = Qi x Ur
	Ui = matmul(Qi, Ur)
	return Ui, S, V

@cr('math.randomized_svd')
def randomized_svd(Ai, r, q, seed=-1):
<<<<<<< HEAD
	'''
	Randomized SVD.

	Args:
		Ai (np.ndarray or cp.ndarray) : Data matrix of shape (m,n) dispersed on each processor.
		r (int) : Target number of modes.
		q (int) : Number of power iterations.
		seed (int, optional) : Seed of the random engine.
			Use a negative value (as default) to avoid seeding.

	Returns:
		[np.ndarray of cp.ndarray, np.ndarray of cp.ndarray, np.ndarray of cp.ndarray]:

			- Ui(m,n)  POD modes dispersed on each processor (must come preallocated).
			- S(n)     singular values.
			- VT(n,n)  right singular vectors (transposed).

	'''
	seed = int(time.time()) if seed < 0 else seed
	np.random.seed(seed=seed)
=======
	r'''
	Parallel randomized singular value decomposition.

	A randomized QR factorization A ~ Q B is followed by the SVD of B.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35

	Args:
		Ai (np.ndarray): Local rows of matrix A (Mi,N), with Mi >= r or Mi = 0 on every rank.
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a negative value picks a random seed, drawn on rank 0 and broadcast (default: ``-1``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Local rows of the left singular vectors U (Mi,r), singular values S (r,) and right singular vectors VT (r,N).
	'''
	Qi, B    = randomized_qr(Ai,r,q,seed=seed)
	Ur, S, V = svd(B)
	
	# Compute Ui = Qi x Ur
	Ui = matmul(Qi, Ur)

	return Ui, S, V

