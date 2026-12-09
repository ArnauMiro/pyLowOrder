#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - regression.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from .maths      import transpose, matmul, inv
from ..utils     import cr_nvtx as cr


# This equation could be moved to the vmath module
@cr('math.least_squares')
def least_squares(A,b):
<<<<<<< HEAD
	'''
	Least squares regression.


	Args:
		A (np.ndarray or cp.ndarray) : Matrix of shape (m,n).
		b (np.ndarray or cp.ndarray) : Vector of shape(m,).

	Returns:
		np.ndarray or cp.ndarray:
			``(A^T * A)^-1 * A^T * b``
=======
	r'''
	Least squares solution of A x = b from the normal equations.

	Computes x = (A^T A)^-1 A^T b.

	Args:
		A (np.ndarray): Matrix A (M,N), with full column rank.
		b (np.ndarray): Right hand side (M,).

	Returns:
		np.ndarray: Solution x (N,).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	A_t = transpose(A)
	normal_matrix = matmul(A_t, A)
	inv_normal_matrix = inv(normal_matrix)
	A_t_b = matmul(A_t, b)
	return matmul(inv_normal_matrix, A_t_b)
	
@cr('math.ridge_regresion')
def ridge_regresion(A,b,lam):
<<<<<<< HEAD
	'''
	Ridge regression.

	Args:
		A (np.ndarray or cp.ndarray) : Matrix of shape (m,n).
		b (np.ndarray or cp.ndarray) : Vector of shape(m,).
		lam (float) : Regularization parameter.

	Returns:
		np.ndarray or cp.ndarray:
			``(A^T * A + lam * I)^-1 * A^T * b``
=======
	r'''
	Ridge regression: least squares with a Tikhonov penalty.

	Minimizes ||A x - b||^2 + lam ||x||^2 by solving the least squares problem of
	A stacked over sqrt(lam) I.

	Args:
		A (np.ndarray): Matrix A (M,N).
		b (np.ndarray): Right hand side (M,).
		lam (float): Regularization weight.

	Returns:
		np.ndarray: Solution x (N,).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	p = cp if type(A) is cp.ndarray else np
	I = p.sqrt(lam)*p.eye(A.shape[1])
	augmented_A = p.vstack([A, I])
	augmented_b = p.hstack([b,p.zeros((I.shape[0],))])
	return least_squares(augmented_A,augmented_b)

