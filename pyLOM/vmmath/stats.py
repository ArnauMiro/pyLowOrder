#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - statistics.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from ..utils     import cr_nvtx as cr, mpi_reduce


@cr('math.RMSE')
def RMSE(A:np.ndarray,B:np.ndarray,relative:bool=True) -> float:
	r'''
<<<<<<< HEAD
	Compute the root mean square error between A and B.
=======
	Root mean square error between two arrays distributed over the MPI ranks.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35

	Args:
		A (np.ndarray): Local part of the reference array.
		B (np.ndarray): Local part of the approximation, with the shape of A.
		relative (bool, optional): Divide by the norm of A instead of the number of entries (default: ``True``).

	Returns:
		float: sqrt(sum((A-B)^2)/sum(A^2)) if relative, else the root mean square of A-B; the same on every rank.
	'''
	p = cp if type(A) is cp.ndarray else np
	diff  = (A-B)
	sum1g = mpi_reduce(p.sum(diff*diff),op='sum',all=True)
	sum2g = mpi_reduce(p.sum(A*A),op='sum',all=True) if relative else mpi_reduce(A.size,op='sum',all=True)
	rmse  = np.sqrt(sum1g/sum2g)
	return float(rmse) # python float, as the compiled build

@cr('math.MAE')
def MAE(A:np.ndarray,B:np.ndarray) -> float:
	r'''
<<<<<<< HEAD
	Compute mean absolute error between A and B.
=======
	Mean absolute error between two arrays distributed over the MPI ranks.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35

	Args:
		A (np.ndarray): Local part of the reference array.
		B (np.ndarray): Local part of the approximation, with the shape of A.

	Returns:
		float: Mean of abs(A-B), the same on every rank.
	'''
	p = cp if type(A) is cp.ndarray else np
	diff  = p.abs(A-B)
	sum1g = mpi_reduce(p.sum(diff),op='sum',all=True)
	sum2g = mpi_reduce(A.size,op='sum',all=True)
	mae   = sum1g/sum2g
	return float(mae) # python float, as the compiled build

@cr('math.r2')
def r2(A:np.ndarray,B:np.ndarray) -> float:
	r'''
<<<<<<< HEAD
	Compute r2 score between A and B.
=======
	Coefficient of determination between two arrays distributed over the MPI ranks.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35

	Args:
		A (np.ndarray): Local part of the reference array.
		B (np.ndarray): Local part of the approximation, with the shape of A.

	Returns:
		float: 1 - sum((A-B)^2)/sum((A-mean(A))^2), the same on every rank.
	'''
	p = cp if type(A) is cp.ndarray else np
	num  = (A-B)
	numg = mpi_reduce(p.sum(num*num),op='sum',all=True)
	sumg = mpi_reduce(p.sum(A),op='sum',all=True)
	sum2g = mpi_reduce(A.size,op='sum',all=True)
	den  = A - sumg/sum2g
	deng = mpi_reduce(p.sum(den*den),op='sum',all=True)
	r2   = 1. - numg/deng
	return float(r2) # python float, as the compiled build

@cr('math.MRE_array')
def MRE_array(A:np.ndarray, B:np.ndarray, axis:int=1) -> np.ndarray:
	r'''
	Mean relative error computed along a certain axis of the array.

	Args:
		A (np.ndarray): original field.
		B (np.ndarray): field which we want to compute the MRE of.
		axis (int, optional): along which axis the MRE will be computed (default: ``1``).

	Returns:
		np.ndarray: Mean relative error.
	'''
	p = cp if type(A) is cp.ndarray else np
	# Compute local sums
	num  = (A-B)
	numg = p.sum(num*num,axis=axis)
	deng = p.sum(B*B,axis=axis)
	# Compute Mean Relative Error (this will be identical on all ranks)
	return numg/deng

