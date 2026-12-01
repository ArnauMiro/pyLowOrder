#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - QR.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp, gpu_to_cpu, cpu_to_gpu
from .maths      import matmul, matmulp, vecmat, transpose
from ..utils     import cr_nvtx as cr, MPI_RANK, MPI_SIZE, mpi_send, mpi_recv, mpi_bcast


def next_power_of_2(n):
	'''
	Find the next power of 2 of n
	'''
	p = 1
	if (n and not(n & (n - 1))):
		return n
	while (p < n): p <<= 1
	return p


@cr('math.qr')
def qr(A):
	'''
	QR factorization using Lapack
		Q(m,n) is the Q matrix 
		R(n,n) is the R matrix semipositive
	'''
	p = cp if type(A) is cp.ndarray else np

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
	'''
	Parallel QR factorization of a real array using Lapack
		Q(m,n) is the Q matrix
		R(n,n) is the R matrix
	'''
	p = cp if type(Ai) is cp.ndarray else np
	_, n = Ai.shape
	# Algorithm 1 from Demmel et al (2012)
	# 1: QR Factorization on Ai to obtain Q1i and Ri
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
		# Decide who sends and who recieves, use R as buffer
		prank = MPI_RANK ^ blevel
		if MPI_RANK & blevel:
			if prank < MPI_SIZE:
				mpi_send(R, prank)
		else:
			if prank < MPI_SIZE:
				R = mpi_recv(source = prank)
				# Store R in the lower part of the C matrix
				C[n:, :] = R
				# 2: QR from the C matrix, reuse C and R
				Q2i, R = qr(C)
				# Store Q2i from this level
				Q2l[2*n*ilevel:2*n*ilevel+2*n, :] = Q2i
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

def qr_streaming(Ai, r, q, seed, local):
	'''
	Internal function
	
	Ai(m,n)  data matrix dispersed on each processor.
	r        target number of modes

	Qi(m,r)  
	B (r,n) 
	'''
	qrfun = qr if local else tsqr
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
		Q2i  = matmulp(transpose(Ai),Qi)
		Yi   = matmul(Ai,Q2i)

	Qi,_ = qrfun(Yi)
	B    = matmulp(transpose(Qi),Ai)

	return Qi, B, Yi

def qr_streaming2(Ai, r, q, seed, local):
	'''
	Internal function
	
	Ai(m,n)  data matrix dispersed on each processor.
	r        target number of modes

	Qi(m,r)  
	B (r,n) 

	Here we only perform the tsqr on GPU while
	matmul happens on CPU.
	'''
	qrfun = qr if local else tsqr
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
		Q2i  = matmulp(transpose(Ai),gpu_to_cpu(Qi)) # on CPU
		Yi   = cpu_to_gpu(matmul(Ai,Q2i)) # on CPU to GPU

	Qi,_ = qrfun(Yi) # on GPU
	B    = cpu_to_gpu(matmulp(transpose(gpu_to_cpu(Qi)),Ai))

	return Qi, B, Yi

@cr('math.randomized_qr')
def randomized_qr(Ai, r, q, seed=-1, local=False, hybrid=False):
	'''
	Ai(m,n)  data matrix dispersed on each processor.
	r        target number of modes

	Qi(m,r)  
	B (r,n) 
	'''
	Qi,B,_ = qr_streaming2(Ai,r,q,seed,local) if hybrid else qr_streaming(Ai,r,q,seed,local)
	return Qi, B

@cr('math.init_qr_streaming')
def init_qr_streaming(Ai, r, q, seed=-1, local=False, hybrid=False):
	'''
	Ai(m,n)  data matrix dispersed on each processor.
	r        target number of modes

	Qi(m,r)  
	B (r,n) 
	'''
	Qi,B,_ = qr_streaming2(Ai,r,q,seed,local) if hybrid else qr_streaming(Ai,r,q,seed,local)
	return Qi, B

@cr('math.qr_iteration')
def update_qr_streaming(Ai, Q1, B1, r, q, seed=-1):
	'''
	Ai(m,n)  new block of the data matrix dispersed on each processor.
	Q1(m,r)  current base dispersed on each processor.
	B1(r,n1) current projection of the old data.
	r        target number of modes
	seed     seed of the random matrix; -1 picks a random one

	Q2(m,r)  
	B2(r,n1+n) 
	'''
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