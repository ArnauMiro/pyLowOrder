#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - statistics.
#
# Last rev: 17/12/2026
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from ..utils     import cr_nvtx as cr, mpi_reduce


@cr('math.RMSE')
def RMSE(A:np.ndarray,B:np.ndarray,relative:bool=True) -> float:
	r'''
	Root mean square error between two arrays distributed over the MPI ranks.

	Args:
		A (np.ndarray): Local part of the reference array.
		B (np.ndarray): Local part of the approximation, with the shape of A.
		relative (bool, optional): Divide by the norm of A instead of the number of entries (default: ``True``).

	Returns:
		float: ``sqrt(sum(|A-B|^2)/sum(|A|^2))`` if relative, else the root mean square of ``|A-B|``; the same on every rank.
	'''
	p = cp if type(A) is cp.ndarray else np
	# Squared moduli, so complex arrays give |A-B|^2
	sum1g = mpi_reduce(p.sum(p.abs(A-B)**2),op='sum',all=True)
	sum2g = mpi_reduce(p.sum(p.abs(A)**2),op='sum',all=True) if relative else mpi_reduce(A.size,op='sum',all=True)
	rmse  = np.sqrt(sum1g/sum2g)
	return float(rmse) # python float, as the compiled build

@cr('math.MAE')
def MAE(A:np.ndarray,B:np.ndarray) -> float:
	r'''
	Mean absolute error between two arrays distributed over the MPI ranks.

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
	Coefficient of determination between two arrays distributed over the MPI ranks.

	Args:
		A (np.ndarray): Local part of the reference array.
		B (np.ndarray): Local part of the approximation, with the shape of A.

	Returns:
		float: ``1 - sum(|A-B|^2)/sum(|A-mean(A)|^2)``, the same on every rank.
	'''
	p = cp if type(A) is cp.ndarray else np
	# Squared moduli, so complex arrays give |A-B|^2 and |A-mean(A)|^2
	numg = mpi_reduce(p.sum(p.abs(A-B)**2),op='sum',all=True)
	sumg = mpi_reduce(p.sum(A),op='sum',all=True)
	sum2g = mpi_reduce(A.size,op='sum',all=True)
	deng = mpi_reduce(p.sum(p.abs(A - sumg/sum2g)**2),op='sum',all=True)
	r2   = 1. - numg/deng
	return float(r2) # python float, as the compiled build

@cr('math.MRE_array')
def MRE_array(A:np.ndarray, B:np.ndarray, axis:int=1) -> np.ndarray:
	r'''
	Relative root mean square error computed along a certain axis of the array.

	Args:
		A (np.ndarray): reference field, real or complex, distributed by rows.
		B (np.ndarray): approximation of A, with the same shape.
		axis (int, optional): along which axis the MRE will be computed (default: ``1``).

	Returns:
		np.ndarray: Relative error ``sqrt(sum(|A-B|^2)/sum(|A|^2))`` along the axis, with A the reference: one value per local row for axis 1, one value per column, the same on every rank, for axis 0.
	'''
	p = cp if type(A) is cp.ndarray else np
	# Local sums of squared moduli, so complex arrays give |A-B|^2 and |A|^2
	numg = p.sum(p.abs(A-B)**2,axis=axis)
	deng = p.sum(p.abs(A)**2,axis=axis)
	# Along axis 0 the sums run over the rows, distributed over the ranks
	if axis == 0:
		numg = mpi_reduce(numg,op='sum',all=True)
		deng = mpi_reduce(deng,op='sum',all=True)
	return p.sqrt(numg/deng)