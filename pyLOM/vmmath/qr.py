#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - QR.
#
# Last rev: 18/12/2026
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp, gpu_to_cpu, cpu_to_gpu
from .maths      import matmul, matmulp, vecmat, transpose
from ..utils     import cr_nvtx as cr, MPI_RANK, MPI_SIZE, mpi_send, mpi_recv, mpi_bcast, raiseError


def next_power_of_2(n):
	r'''
	Smallest power of 2 that is greater than or equal to n.

	Args:
		n (int): A positive integer.

	Returns:
		int: The next power of 2 (n itself if it already is one).
	'''
	p = 1
	if (n and not(n & (n - 1))):
		return n
	while (p < n): p <<= 1
	return p


@cr('math.qr')
def qr(A):
	r'''
	QR factorization with LAPACK.

	The signs are fixed so that the diagonal of R is non negative.

	Args:
		A (np.ndarray): Matrix A (M,N), with M >= N or M = 0.

	Returns:
		tuple[np.ndarray, np.ndarray]: Matrix Q (M,N) with orthonormal columns and upper triangular matrix R (N,N). An empty A (M = 0, e.g. the empty partition of a rank) gives an empty Q and a zero R.
	'''
	p = cp if type(A) is cp.ndarray else np
	# An empty matrix (no rows, e.g. the empty partition of a rank): no Q and a zero R
	if A.shape[0] == 0: return p.zeros(A.shape,A.dtype), p.zeros((A.shape[1],A.shape[1]),A.dtype)

	Q, R = p.linalg.qr(A)

	# Semi-positive solution of the QR
	d = np.sign(np.diag(R.real))
	d[d == 0] = 1 
	d = d.astype(A.dtype)
	R = vecmat(d, R) 
	Q = vecmat(d, Q, transposed=True)

	return Q, R

@cr('math.tsqr')
def tsqr(Ai):
	r'''
	Parallel tall and skinny QR factorization (Algorithm 1 of Demmel et al., 2012).

	The rows of A are distributed over the MPI ranks. Each rank factorizes its
	rows and the R factors are combined along a binary tree.

	A rank may hold no rows (an empty partition, such as the master rank of
	Alya). Its R is zero, and a rank that receives with a zero R keeps its
	partner's R instead of factorizing, so R and the rows of Q on the other
	ranks are the same as without the empty rank.

	Args:
		Ai (np.ndarray): Local rows of matrix A (Mi,N), with Mi >= N or Mi = 0 on every rank.

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of Q (Mi,N) and the matrix R (N,N), the same on every rank.
	'''
	m, n = Ai.shape
	if 0 < m < n: raiseError(f'TSQR needs at least as many rows as columns on each rank with rows, but this rank has {m} rows and {n} columns. Use svd instead, or fewer ranks.')
	p = cp if type(Ai) is cp.ndarray else np
	# Algorithm 1 from Demmel et al (2012)
	# 1: QR Factorization on Ai to obtain Q1i and Ri (an empty partition gives a zero Ri)
	Q1i, R    = qr(Ai)
	nextPower = next_power_of_2(MPI_SIZE)
	nlevels   = int(np.log2(nextPower))
	QW        = p.eye(n, dtype = Ai.dtype)
	C         = p.zeros((2*n, n), Ai.dtype)
	Q2l       = p.zeros((2*n*nlevels, n), Ai.dtype)
	blevel    = 1
	for ilevel in range(nlevels):
		# Store R in the upper part of the C matrix
		C[:n, :] = R
		# Decide who sends and who receives, use R as buffer
		prank = MPI_RANK ^ blevel
		if MPI_RANK & blevel:
			if prank < MPI_SIZE:
				mpi_send(R, prank)
		else:
			if prank < MPI_SIZE:
				R = mpi_recv(source = prank)
				if C[:n, :].any():
					# Store R in the lower part of the C matrix
					C[n:, :] = R
					# 2: QR from the C matrix, reuse C and R
					Q2i, R = qr(C)
					# Store Q2i from this level
					Q2l[2*n*ilevel:2*n*ilevel+2*n, :] = Q2i
				else:
					# This rank and the ranks it received from hold no rows (empty partitions, zero R):
					# keep the partner's R and pass all of Q to it, Q2i = [0; I]. The QR of [0; R]
					# would lose the orthonormality of Q when A is rank deficient
					Q2l[2*n*ilevel+n:2*n*ilevel+2*n, :] = p.eye(n, dtype = Ai.dtype)
		blevel <<= 1
	# At this point R is correct on processor 0
	# Broadcast R and its part of the Q matrix
	if MPI_SIZE > 1:
		blevel = 1 << (nlevels - 1)
		mask   = blevel - 1
	for ilevel in reversed(range(nlevels)):
		if MPI_RANK & mask == 0:
			# Obtain Q2i for this level - use C as buffer
			C = Q2l[2*n*ilevel:2*n*ilevel+2*n, :]
			# Multiply by QW either set to identity or allocated to a value
			# Store into Q2i
			Q2i = matmul(C, QW)
			# Communications scheme
			prank = MPI_RANK^blevel
			if MPI_RANK & blevel:
				if prank < MPI_SIZE:
					C = mpi_recv(source = prank)
					# Recover R from the upper part of C and QW from the lower part
					R  = C[:n, :]
					QW = C[n:, :]
			else:
				if prank < MPI_SIZE:
					# Set up C matrix for sending
					# Store R in the upper part and Q2i on the lower part
					# Store Q2i of this rank to QW
					C[:n, :] = R
					C[n:, :] = Q2i[n:, :]
					QW       = Q2i[:n, :]
					mpi_send(C, prank)
		blevel >>= 1
		mask   >>= 1
	# Multiply Q1i and QW to obtain Qi
	Qi = matmul(Q1i, QW)
	return Qi,R

# Bytes of the row blocks that tsqr_inplace factorizes and multiplies one at a time
QR_INPLACE_BLOCK_BYTES = 2**27

def tsqr_inplace_blocks(m, n, itemsize, block_rows=0):
	r'''
	Row bounds of the blocks that tsqr_inplace works on, the same in the Python and the compiled versions.

	The m rows are split as evenly as possible into blocks of at least block_rows rows,
	and at least n rows. A single block holds all the rows when there are fewer than
	twice that many.

	Args:
		m (int): Number of local rows.
		n (int): Number of columns.
		itemsize (int): Bytes of an element.
		block_rows (int, optional): Rows of a block; 0 picks the rows of QR_INPLACE_BLOCK_BYTES (default: ``0``).

	Returns:
		np.ndarray: Bounds of the blocks (nblocks+1,), from 0 to m.
	'''
	if block_rows <= 0: block_rows = -(-QR_INPLACE_BLOCK_BYTES//max(n*itemsize,1))
	block_rows = max(block_rows,n,1)
	nblocks    = max(1,m//block_rows)
	return np.array([(k*m)//nblocks for k in range(nblocks+1)],dtype=np.int64)

@cr('math.tsqr_inplace')
def tsqr_inplace(Ai, block_rows=0):
	r'''
	Parallel tall and skinny QR factorization that writes Q over A.

	The factorization of tsqr (Algorithm 1 of Demmel et al., 2012, with the same
	reduction tree over the ranks, the same handling of empty partitions and the
	same signs), for matrices too large to keep A and Q at the same time. Each rank
	factorizes its rows in blocks (a sequential TSQR inside the rank: the QR of every
	block, then the QR of their stacked R) and writes Q over A, block by block, so
	besides A it needs about three blocks and some small matrices, where tsqr needs
	about four times A.

	With a single block on each rank (up to QR_INPLACE_BLOCK_BYTES of data, 128 MiB,
	or less than twice that) Q and R are bitwise those of tsqr. With several blocks
	the local factorization runs the same operations in another order, so Q and R
	match those of tsqr to rounding.

	Args:
		Ai (np.ndarray): Local rows of matrix A (Mi,N), C contiguous, with Mi >= N or Mi = 0 on every rank. Overwritten with Q.
		block_rows (int, optional): Rows of a block (at least N); 0 picks the rows of QR_INPLACE_BLOCK_BYTES (default: ``0``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of Q (Mi,N), stored in Ai, and the matrix R (N,N), the same on every rank.
	'''
	m, n = Ai.shape
	if 0 < m < n: raiseError(f'TSQR needs at least as many rows as columns on each rank with rows, but this rank has {m} rows and {n} columns. Use svd instead, or fewer ranks.')
	if not Ai.flags['C_CONTIGUOUS']: raiseError('tsqr_inplace needs a C contiguous matrix, as it writes Q over it')
	p = cp if type(Ai) is cp.ndarray else np
	# 1: QR factorization of the rows of this rank, block by block, written over Ai
	bounds  = tsqr_inplace_blocks(m,n,Ai.dtype.itemsize,block_rows)
	nblocks = bounds.shape[0] - 1
	if nblocks == 1:
		Q1i, R = qr(Ai)
		Ai[:]  = Q1i
		del Q1i
	else:
		Rs = p.zeros((nblocks*n,n),Ai.dtype)
		for k in range(nblocks):
			Q1b, Rb = qr(Ai[bounds[k]:bounds[k+1]])
			Ai[bounds[k]:bounds[k+1]] = Q1b
			Rs[k*n:(k+1)*n,:] = Rb
			del Q1b
		# QR of the stacked R of the blocks: the R of this rank and a factor for each block
		Q2s, R = qr(Rs)
		del Rs
	# 2: reduction of the R of the ranks along the binary tree, as in tsqr
	nextPower = next_power_of_2(MPI_SIZE)
	nlevels   = int(np.log2(nextPower))
	QW        = p.eye(n, dtype = Ai.dtype)
	C         = p.zeros((2*n, n), Ai.dtype)
	Q2l       = p.zeros((2*n*nlevels, n), Ai.dtype)
	blevel    = 1
	for ilevel in range(nlevels):
		# Store R in the upper part of the C matrix
		C[:n, :] = R
		# Decide who sends and who receives, use R as buffer
		prank = MPI_RANK ^ blevel
		if MPI_RANK & blevel:
			if prank < MPI_SIZE:
				mpi_send(R, prank)
		else:
			if prank < MPI_SIZE:
				R = mpi_recv(source = prank)
				if C[:n, :].any():
					# Store R in the lower part of the C matrix
					C[n:, :] = R
					# QR from the C matrix, reuse C and R
					Q2i, R = qr(C)
					# Store Q2i from this level
					Q2l[2*n*ilevel:2*n*ilevel+2*n, :] = Q2i
				else:
					# This rank and the ranks it received from hold no rows (empty partitions, zero R):
					# keep the partner's R and pass all of Q to it, Q2i = [0; I]
					Q2l[2*n*ilevel+n:2*n*ilevel+2*n, :] = p.eye(n, dtype = Ai.dtype)
		blevel <<= 1
	# Broadcast R and the part of Q of each rank
	if MPI_SIZE > 1:
		blevel = 1 << (nlevels - 1)
		mask   = blevel - 1
	for ilevel in reversed(range(nlevels)):
		if MPI_RANK & mask == 0:
			# Obtain Q2i for this level - use C as buffer
			C   = Q2l[2*n*ilevel:2*n*ilevel+2*n, :]
			Q2i = matmul(C, QW)
			prank = MPI_RANK^blevel
			if MPI_RANK & blevel:
				if prank < MPI_SIZE:
					C = mpi_recv(source = prank)
					# Recover R from the upper part of C and QW from the lower part
					R  = C[:n, :]
					QW = C[n:, :]
			else:
				if prank < MPI_SIZE:
					# Store R in the upper part and Q2i on the lower part, Q2i of this rank to QW
					C[:n, :] = R
					C[n:, :] = Q2i[n:, :]
					QW       = Q2i[:n, :]
					mpi_send(C, prank)
		blevel >>= 1
		mask   >>= 1
	# 3: Q of this rank, Qi = Q1i QW, written over Ai block by block. With several blocks
	# the factor of block k is its part of the QR of the stacked R, times QW
	if nblocks == 1:
		if MPI_SIZE > 1: Ai[:] = matmul(Ai, p.ascontiguousarray(QW))
	else:
		for k in range(nblocks):
			Wk = matmul(p.ascontiguousarray(Q2s[k*n:(k+1)*n,:]), p.ascontiguousarray(QW))
			Ai[bounds[k]:bounds[k+1]] = matmul(Ai[bounds[k]:bounds[k+1]], Wk)
	return Ai, R

def qr_streaming(Ai, r, q, seed, local):
	r'''
	Randomized QR factorization, returning also the sketch (internal function).

	Args:
		Ai (np.ndarray): Local rows of the data matrix A (Mi,N), with Mi >= r or Mi = 0 on every rank.
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a negative value picks a random seed, drawn on rank 0 and broadcast so every rank uses the same sketch (default: ``-1``).
		local (bool): Factorize the rows of each rank on their own, without the parallel TSQR.

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Local rows of the basis Q (Mi,r), projection B = Q^T A (r,N) and local rows of the sketch Y (Mi,r).
	'''
	qrfun = qr if local else tsqr
	# A local QR uses only the rows of this rank: no sum of the products over the ranks
	mmp   = matmul if local else matmulp
	p = cp if type(Ai) is cp.ndarray else np
	_, n  = Ai.shape
	# seed=-1 picks a random seed. Each rank holds some rows of A and the sketch is Y = A*Omega,
	# so every rank must draw the same Omega: rank 0 picks the seed and broadcasts it.
	# Seeds stay below 2**30 to leave room for the block offset of update_qr_streaming.
	# A local QR is independent on each rank, so it picks its own seed without a broadcast.
	if seed < 0:
		seed = np.random.default_rng().integers(2**30) if local else mpi_bcast(np.random.default_rng().integers(2**30))
	omega = p.asarray(np.random.default_rng(seed).random((n, r)), dtype=Ai.dtype)
	Yi = matmul(Ai,omega)
	# QR factorization on A
	for j in range(q):
		Qi,_ = qrfun(Yi)
		Q2i  = mmp(transpose(Ai),Qi)
		Yi   = matmul(Ai,Q2i)

	Qi,_ = qrfun(Yi)
	B    = mmp(transpose(Qi),Ai)

	return Qi, B, Yi

def qr_streaming2(Ai, r, q, seed, local):
	r'''
	Randomized QR factorization with the products on the CPU and the QR on the GPU (internal function).

	Same result as qr_streaming.

	Args:
		Ai (np.ndarray): Local rows of the data matrix A (Mi,N), with Mi >= r or Mi = 0 on every rank.
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a negative value picks a random seed, drawn on rank 0 and broadcast so every rank uses the same sketch (default: ``-1``).
		local (bool): Factorize the rows of each rank on their own, without the parallel TSQR.

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Local rows of the basis Q (Mi,r), projection B = Q^T A (r,N) and local rows of the sketch Y (Mi,r).
	'''
	qrfun = qr if local else tsqr
	# A local QR uses only the rows of this rank: no sum of the products over the ranks
	mmp   = matmul if local else matmulp
	Ai = gpu_to_cpu(Ai) # Ensure Ai is on CPU
	_, n = Ai.shape
	# Random seed and Omega as in qr_streaming
	if seed < 0:
		seed = np.random.default_rng().integers(2**30) if local else mpi_bcast(np.random.default_rng().integers(2**30))
	omega = np.random.default_rng(seed).random((n, r)).astype(Ai.dtype) # on CPU
	Yi = cpu_to_gpu(matmul(Ai,omega)) # on CPU to GPU
	# QR factorization on A
	for j in range(q):
		Qi,_ = qrfun(Yi) # on GPU
		Q2i  = mmp(transpose(Ai),gpu_to_cpu(Qi)) # on CPU
		Yi   = cpu_to_gpu(matmul(Ai,Q2i)) # on CPU to GPU

	Qi,_ = qrfun(Yi) # on GPU
	B    = cpu_to_gpu(mmp(transpose(gpu_to_cpu(Qi)),Ai))

	return Qi, B, Yi

@cr('math.randomized_qr')
def randomized_qr(Ai, r, q, seed=-1, local=False, hybrid=False):
	r'''
	Randomized QR factorization A ~ Q B.

	Args:
		Ai (np.ndarray): Local rows of the data matrix A (Mi,N), with Mi >= r or Mi = 0 on every rank.
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a negative value picks a random seed, drawn on rank 0 and broadcast so every rank uses the same sketch (default: ``-1``).
		local (bool, optional): Factorize the rows of each rank on their own, without the parallel TSQR (default: ``False``).
		hybrid (bool, optional): Compute the products on the CPU and the QR on the GPU (default: ``False``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of the basis Q (Mi,r) and projection B = Q^T A (r,N).
	'''
	if 0 < Ai.shape[0] < r: raiseError(f'The randomized QR needs at least r rows on each rank with rows, but this rank has {Ai.shape[0]} rows and r = {r}. Use a smaller r, or fewer ranks.')
	Qi,B,_ = qr_streaming2(Ai,r,q,seed,local) if hybrid else qr_streaming(Ai,r,q,seed,local)
	return Qi, B

@cr('math.local_randomized_qr')
def local_randomized_qr(A, r, q, seed=-1):
	r'''
	Randomized QR factorization A ~ Q B of the rows of each rank on their own, without the parallel TSQR.

	Args:
		A (np.ndarray): Local rows of the data matrix A (Mi,N), with Mi >= r or Mi = 0 on every rank.
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a negative value picks a random seed on each rank, without a broadcast (default: ``-1``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local basis Q (Mi,r) and projection B = Q^T A (r,N).
	'''
	return randomized_qr(A,r,q,seed,local=True)

@cr('math.init_qr_streaming')
def init_qr_streaming(Ai, r, q, seed=-1, local=False, hybrid=False):
	r'''
	First step of a streaming randomized QR factorization.

	Factorizes the first block of data; the next blocks are added with
	update_qr_streaming.

	Args:
		Ai (np.ndarray): Local rows of the first block of data (Mi,N), with Mi >= r or Mi = 0 on every rank.
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a negative value picks a random seed, drawn on rank 0 and broadcast so every rank uses the same sketch (default: ``-1``).
		local (bool, optional): Factorize the rows of each rank on their own, without the parallel TSQR (default: ``False``).
		hybrid (bool, optional): Compute the products on the CPU and the QR on the GPU (default: ``False``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of the basis Q (Mi,r) and projection B = Q^T A (r,N).
	'''
	if 0 < Ai.shape[0] < r: raiseError(f'The randomized QR needs at least r rows on each rank with rows, but this rank has {Ai.shape[0]} rows and r = {r}. Use a smaller r, or fewer ranks.')
	Qi,B,_ = qr_streaming2(Ai,r,q,seed,local) if hybrid else qr_streaming(Ai,r,q,seed,local)
	return Qi, B

@cr('math.qr_iteration')
def update_qr_streaming(Ai, Q1, B1, r, q, seed=-1):
	r'''
	Add a new block of data to a streaming randomized QR factorization.

	The data seen so far is only known through its factorization Q1 B1, so the
	sketch and the power iterations work with A = [Q1 B1 | Ai].

	Args:
		Ai (np.ndarray): Local rows of the new block of data (Mi,N), with Mi >= r or Mi = 0 on every rank.
		Q1 (np.ndarray): Local rows of the current basis (Mi,r).
		B1 (np.ndarray): Current projection of the data seen so far (r,N1).
		r (int): Target number of modes.
		q (int): Number of power iterations.
		seed (int, optional): Seed of the random sketch; a fixed seed is offset by N1, so the same seed and blocks give the same result, and a negative value picks a random seed on rank 0 and broadcasts it (default: ``-1``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of the new basis Q2 (Mi,r) and projection of all the data B2 (r,N1+N).
	'''
	if 0 < Ai.shape[0] < r: raiseError(f'The randomized QR needs at least r rows on each rank with rows, but this rank has {Ai.shape[0]} rows and r = {r}. Use a smaller r, or fewer ranks.')
	p = cp if type(Ai) is cp.ndarray else np
	_, n  = Ai.shape
	n1    = B1.shape[1]
	# Each block needs its own Omega: with the same Omega, the accumulated sketch only sees the
	# sum of the blocks. A fixed seed is offset by the number of columns already processed, so the
	# same seed and blocks give the same result. seed=-1 picks a random seed on rank 0 and
	# broadcasts it, because every rank must draw the same Omega (see qr_streaming).
	seed  = mpi_bcast(np.random.default_rng().integers(2**30)) if seed < 0 else seed + n1
	omega = p.asarray(np.random.default_rng(seed).random((n1+n, r)), dtype=Ai.dtype)
	# The old data is only known through its projection Q1*B1, so the sketch and the power
	# iterations use A = [Q1*B1 | Ai], which stands for all the data so far:
	#   Y = A*Omega = Q1*(B1*Omega_1) + Ai*Omega_2
	#   Y <- A*A^T*Y = Q1*(B1*B1^T)*(Q1^T*Y) + Ai*(Ai^T*Y)
	# Iterating with Ai alone would converge to the modes of the new block, not of all the data.
	Y     = matmul(Q1,matmul(B1,p.ascontiguousarray(omega[:n1]))) + matmul(Ai,p.ascontiguousarray(omega[n1:]))
	if q > 0:
		BBt = matmul(B1,transpose(B1))
		Q1t = transpose(Q1)
		At  = transpose(Ai)
	for jj in range(q):
		Qy,_ = tsqr(Y)
		Y    = matmul(Q1,matmul(BBt,matmulp(Q1t,Qy))) + matmul(Ai,matmulp(At,Qy))
	Q2,_  = tsqr(Y)
	Q2Q1  = matmulp(transpose(Q2), Q1)
	B2o   = matmul(Q2Q1, B1)
	B2n   = matmulp (transpose(Q2), Ai)
	B2    = p.hstack((B2o, B2n))

	return Q2, B2