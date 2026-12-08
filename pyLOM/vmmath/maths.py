#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - vector/matrix math.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from ..utils     import cr_nvtx as cr, mpi_reduce, gpu_to_cpu, raiseError


## Python functions
@cr('math.transpose')
def transpose(A:np.ndarray) -> np.ndarray:
	r'''
	Transpose of a matrix.

	Args:
		A (np.ndarray): Matrix A (M,N).

	Returns:
		np.ndarray: Transposed matrix (N,M).
	'''
	p = cp if type(A) is cp.ndarray else np
	return p.transpose(A)

@cr('math.vector_sum')
def vector_sum(v:np.ndarray,start:int=0) -> float:
	r'''
	Sum of the entries of a vector.

	Args:
		v (np.ndarray): Vector (N,).
		start (int, optional): First position of the vector that is summed (default: ``0``).

	Returns:
		float: Sum of v[start:].
	'''
	p = cp if type(v) is cp.ndarray else np
	return float(p.sum(v[start:])) # python float, as the compiled build

@cr('math.vector_norm')
def vector_norm(v:np.ndarray,start:int=0) -> float:
	r'''
	L2 norm of a vector.

	Args:
		v (np.ndarray): Vector (N,).
		start (int, optional): First position of the vector included in the norm (default: ``0``).

	Returns:
		float: L2 norm of v[start:].
	'''
	p = cp if type(v) is cp.ndarray else np
	return float(p.linalg.norm(v[start:],2)) # python float, as the compiled build

@cr('math.vector_mean')
def vector_mean(v:np.ndarray,start:int=0) -> float:
	r'''
	Mean of the entries of a vector.

	Args:
		v (np.ndarray): Vector (N,).
		start (int, optional): First position of the vector included in the mean (default: ``0``).

	Returns:
		float: Mean of v[start:].
	'''
	p = cp if type(v) is cp.ndarray else np
	return float(p.mean(v[start:])) # python float, as the compiled build

@cr('math.vdot')
def vdot(u:np.ndarray,v:np.ndarray) -> complex:
	r'''
	Inner product of two complex vectors, conjugating the first
	argument (numpy vdot convention): vdot(u,v) = sum(conj(u)*v)

	Args:
		u (np.ndarray): first complex vector (conjugated)
		v (np.ndarray): second complex vector

	Result:
		complex: inner product of u and v
	'''
	p = cp if type(u) is cp.ndarray else np
	return p.vdot(u,v)

@cr('math.matmul')
def matmul(A:np.ndarray,B:np.ndarray) -> np.ndarray:
	r'''
	Matrix product C = A B.

	Args:
		A (np.ndarray): Matrix A (M,Q).
		B (np.ndarray): Matrix B (Q,N).

	Returns:
		np.ndarray: Matrix C (M,N).
	'''
	# The inner sizes of two matrices must agree: same check as the compiled version
	if A.ndim == 2 and B.ndim == 2 and A.shape[1] != B.shape[0]:
		raiseError(f'Matrix <A> is {A.shape[0]}x{A.shape[1]} and <B> is {B.shape[0]}x{B.shape[1]}: the inner sizes differ')
	p = cp if type(A) is cp.ndarray else np
	return p.matmul(A,B)

@cr('math.matmulp')
def matmulp(A:np.ndarray,B:np.ndarray) -> np.ndarray:
	r'''
	Matrix product C = A B of two matrices distributed over the MPI ranks.

	Each rank holds some columns of A and the matching rows of B; the partial
	products are summed over the ranks, so every rank gets the whole C.

	Args:
		A (np.ndarray): Local columns of matrix A (M,Q).
		B (np.ndarray): Local rows of matrix B (Q,N).

	Returns:
		np.ndarray: Matrix C (M,N), the same on every rank.
	'''
	# The inner sizes of two matrices must agree: same check as the compiled version
	if A.ndim == 2 and B.ndim == 2 and A.shape[1] != B.shape[0]:
		raiseError(f'Matrix <A> is {A.shape[0]}x{A.shape[1]} and <B> is {B.shape[0]}x{B.shape[1]}: the inner sizes differ')
	p = cp if type(A) is cp.ndarray else np
	aux = p.matmul(A,B)
	return mpi_reduce(aux, root = 0, op = 'sum', all = True)

@cr('math.vecmat')
def vecmat(v:np.ndarray,A:np.ndarray,transposed:bool=False) -> np.ndarray:
	r'''
	Product of a diagonal matrix, given by a vector, and a matrix.

	Computes C = diag(v) A, which scales row i of A by v[i], or, when
	transposed is True, C = A diag(v), which scales column i of A by v[i].

	Args:
		v (np.ndarray): Vector v (M,) or (N,) when transposed.
		A (np.ndarray): Matrix A (M,N).
		transposed (bool, optional): Scale the columns of A instead of its rows (default: ``False``).

	Returns:
		np.ndarray: Matrix C (M,N).
	'''
	p = cp if type(v) is cp.ndarray else np
	C = p.zeros_like(A)
	if transposed == False:
		for ii in range(v.shape[0]):
			C[ii,:] = v[ii]*A[ii,:]
	else:
		for ii in range(v.shape[0]):
			C[:,ii] = v[ii]*A[:,ii]
	return C

@cr('math.argsort')
def argsort(v:np.ndarray) -> np.ndarray:
	r'''
	Indices that sort a vector in ascending order.

	The sort is stable: equal values keep their order. Complex values are sorted
	by their real part and then by their imaginary part.

	Args:
		v (np.ndarray): Vector v (N,).

	Returns:
		np.ndarray: Indices that sort v (N,).
	'''
	p = cp if type(v) is cp.ndarray else np
	# Stable: equal values keep their order, as the compiled version
	return p.argsort(v,kind='stable')

@cr('math.diag')
def diag(A:np.ndarray) -> np.ndarray:
	r'''
	Diagonal of a matrix, or diagonal matrix built from a vector.

	Args:
		A (np.ndarray): Matrix (M,M) or vector (M,).

	Returns:
		np.ndarray: Diagonal of A (M,) if A is a matrix, or a matrix (M,M) with A on its diagonal if A is a vector.
	'''
	p = cp if type(A) is cp.ndarray else np
	return p.diag(A)

@cr('math.eigen')
def eigen(A:np.ndarray) -> np.ndarray:
	r'''
	Eigenvalues and right eigenvectors of a square matrix.

	The entry of largest magnitude of each eigenvector is made real and positive,
	so the result does not depend on the LAPACK build. The eigenvectors of a
	conjugate pair of eigenvalues stay conjugate.

	.. warning::
		The computation always runs on the CPU, also for GPU arrays, until cupy
		implements linalg.eig.

	Args:
		A (np.ndarray): Matrix A (M,M).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Real part of the eigenvalues (M,), imaginary part of the eigenvalues (M,) and right eigenvectors (M,M), one per column.
	'''
	A = gpu_to_cpu(A)
	w,vecs = np.linalg.eig(A)
	real   = np.real(w)
	imag   = np.imag(w)
	# Phase convention: the entry of largest magnitude of each eigenvector is made real
	# and positive. LAPACK makes it real but its sign depends on the build. The two
	# vectors of a conjugate pair take the same entry, so they stay conjugate.
	# Same rule as the compiled version.
	j    = np.argmax(np.abs(vecs),axis=0)
	ph   = vecs[j,np.arange(vecs.shape[1])]
	vecs = vecs*(np.conj(ph)/np.abs(ph))[None,:]
	return real, imag, vecs

@cr('math.polar')
def polar(rreal:np.ndarray, iimag:np.ndarray) -> np.ndarray:
	r'''
	Polar form of complex numbers given by their real and imaginary parts.

	Args:
		rreal (np.ndarray): Real parts.
		iimag (np.ndarray): Imaginary parts.

	Returns:
		tuple[np.ndarray, np.ndarray]: Modulus and argument (in radians).
	'''
	p = cp if type(rreal) is cp.ndarray else np
	mod = p.sqrt(rreal*rreal + iimag*iimag)
	arg = p.arctan2(iimag, rreal)
	return mod, arg

@cr('math.vandermonde')
def vandermonde(rreal:np.ndarray, iimag:np.ndarray, m:int, n:int) -> np.ndarray:
	r'''
	Vandermonde matrix of the eigenvalues mu = real + i imag.

	Column j holds mu**j.

	Args:
		rreal (np.ndarray): Real parts of the eigenvalues (M,).
		iimag (np.ndarray): Imaginary parts of the eigenvalues (M,).
		m (int): Number of rows (the number of eigenvalues).
		n (int): Number of columns.

	Returns:
		np.ndarray: Complex Vandermonde matrix (m,n).
	'''
	p = cp if type(rreal) is cp.ndarray else np
	dtype = p.complex128 if rreal.dtype == p.double else p.complex64
	Vand  = p.zeros((m, n), dtype=dtype)
	for icol in range(n):
		Vand[:, icol] = (rreal + iimag*1j)**icol
	return Vand

@cr('math.vandermondeTime')
def vandermondeTime(rreal:np.ndarray, iimag:np.ndarray, m:int, time:np.ndarray) -> np.ndarray:
	r'''
	Vandermonde matrix of the eigenvalues mu = real + i imag at given instants.

	Column j holds mu**time[j]; time counts time steps.

	Args:
		rreal (np.ndarray): Real parts of the eigenvalues (M,).
		iimag (np.ndarray): Imaginary parts of the eigenvalues (M,).
		m (int): Number of rows (the number of eigenvalues).
		time (np.ndarray): Instants, in time steps (N,).

	Returns:
		np.ndarray: Complex Vandermonde matrix (m,N).
	'''
	p = cp if type(rreal) is cp.ndarray else np
	dtype = p.complex128 if rreal.dtype == p.double else p.complex64
	n = time.shape[0]
	Vand  = p.zeros((m, n), dtype=dtype)
	for it, t in enumerate(time):
		Vand[:, it] = (rreal + iimag*1j)**t
	return Vand

@cr('math.cholesky')
def cholesky(A:np.ndarray) -> np.ndarray:
	r'''
	Lower Cholesky factor of a Hermitian positive definite matrix.

	Args:
		A (np.ndarray): Matrix A (M,M).

	Returns:
		np.ndarray: Lower triangular matrix L (M,M) such that A = L L^H.
	'''
	p = cp if type(A) is cp.ndarray else np
	return p.linalg.cholesky(A)

@cr('math.conj')
def conj(A:np.ndarray) -> np.ndarray:
	r'''
	Complex conjugate.

	Args:
		A (np.ndarray): Number, vector or matrix.

	Returns:
		np.ndarray: Conjugate of A, with the shape of A.
	'''
	p = cp if type(A) is cp.ndarray else np
	return p.conj(A)

@cr('math.inv')
def inv(A:np.ndarray) -> np.ndarray:
	r'''
	Inverse of a square matrix.

	Args:
		A (np.ndarray): Matrix A (M,M).

	Returns:
		np.ndarray: Inverse of A (M,M).
	'''
	p = cp if type(A) is cp.ndarray else np
	return p.linalg.inv(A)

@cr('math.flip')
def flip(A:np.ndarray) -> np.ndarray:
	r'''
	Reverse the order of the entries of an array along every axis.

	Args:
		A (np.ndarray): Matrix A (M,N).

<<<<<<< HEAD
@cr('math.dagger')
def dagger(A:np.ndarray) -> np.ndarray:
	r'''
	Returns the dagger (conjugated transpose) of complex A

	Args:
		A (np.ndarray): Matrix A (M,N)
	
	Result:
		np.ndarray: Dagger of A (N,M)
	'''
	return conj(transpose(A))
=======
	Returns:
		np.ndarray: Flipped A (M,N).
	'''
	p = cp if type(A) is cp.ndarray else np
	return p.flip(A)
>>>>>>> 6d2d70ed04919f297aa3356dadac0892b09e8ec7

@cr('math.abs')
def abs(v:np.ndarray) -> np.ndarray:
	r'''
<<<<<<< HEAD
	Returns the pointwise absolute value of vector v

	Args:
		v (np.ndarray): Vector v (M,)
	
	Result:
		np.ndarray: Absolute value version of v (M,)
=======
	Conjugate transpose of a matrix.

	Args:
		A (np.ndarray): Matrix A (M,N).

	Returns:
		np.ndarray: Conjugate transpose of A (N,M).
>>>>>>> 6d2d70ed04919f297aa3356dadac0892b09e8ec7
	'''
	p = cp if type(v) is cp.ndarray else np
	return p.abs(v)