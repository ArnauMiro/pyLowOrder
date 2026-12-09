#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - truncation.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from .maths      import vector_norm, vector_sum
from ..utils     import cr_nvtx as cr, mpi_reduce


def compute_truncation_residual(S, r):
	r'''
<<<<<<< HEAD
	Compute the truncation residual.

	Args:
		S (np.ndarray) : Vector.
		r (float) : Precision. Must satisfy ``r < 1`` where:
	
			- ``r > 0``: target residual.
			- ``r < 0``: fraction of cumulative energy to retain.
	
	Returns:
		int:
			Index of truncation.
=======
	Number of modes to keep for a target residual or energy fraction.

	Args:
		S (np.ndarray): Singular values, in decreasing order (N,).
		r (float): Truncation criterion, with -1 <= r < 1. If r > 0 it is the target residual: the modes are kept while the norm of the singular values left out, relative to the norm of all of them, is at least r. If r < 0, abs(r) is the fraction of the cumulative sum of the singular values to retain.

	Returns:
		int: Number of modes to keep.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	N = 0
	if r > 0:
		normS = vector_norm(S,0)
		for ii in range(S.shape[0]):
			accumulative = vector_norm(S,ii)/normS
			if accumulative < r: break
			N += 1
	else:
		r = abs(r)
		normS = vector_sum(S,0)
		accumulative = 0
		for ii in range(S.shape[0]):
			accumulative += S[ii]/normS
			N += 1		
			if accumulative > r: break
	return N

@cr('math.local_energy')
def local_energy(original, rec):
<<<<<<< HEAD
	'''
	Compute reconstruction energy considering that the data is only in one processor and there's no data sharing between cores. Energy defined as as in :
	Eivazi, H., Le Clainche, S., Hoyas, S., & Vinuesa, R. (2022). 
	Towards extraction of orthogonal and parsimonious non-linear modes from turbulent flows. 
	Expert Systems with Applications, 202, 117038.
	https://doi.org/10.1016

	Args:
		original (np.ndarray or cp.ndarray).
		rec (np.ndarray or cp.ndarray).

	Returns:
		float:
			Reconstruction energy.
=======
	r'''
	Fraction of the energy captured by a reconstruction, on local data only.

	Computes E = 1 - ||original - rec||^2 / ||original||^2 with the data of this
	rank alone (no communication).

	Energy as defined in Eivazi, H., Le Clainche, S., Hoyas, S. and Vinuesa, R.
	(2022), Towards extraction of orthogonal and parsimonious non-linear modes from
	turbulent flows, Expert Systems with Applications, 202, 117038,
	doi: 10.1016/j.eswa.2022.117038.

	Args:
		original (np.ndarray): Original data.
		rec (np.ndarray): Reconstructed data, with the shape of original.

	Returns:
		float: Energy fraction E.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	p = cp if type(original) is cp.ndarray else np
	# Compute local sums
	local_num = p.sum((original - rec) ** 2)
	local_den = p.sum(original ** 2)

	# Compute Ek (this will be identical on all ranks)
	return float(1 - local_num / local_den) # python float, as the compiled build

@cr('math.energy')
def energy(original, rec):
<<<<<<< HEAD
	'''
	Compute reconstruction energy as in:
	Eivazi, H., Le Clainche, S., Hoyas, S., & Vinuesa, R. (2022). 
	Towards extraction of orthogonal and parsimonious non-linear modes from turbulent flows. 
	Expert Systems with Applications, 202, 117038.
	https://doi.org/10.1016

	Args:
		original (np.ndarray or cp.ndarray).
		rec (np.ndarray or cp.ndarray).

	Returns:
		float:
			Reconstruction energy.
=======
	r'''
	Fraction of the energy captured by a reconstruction, over all the ranks.

	Computes E = 1 - ||original - rec||^2 / ||original||^2, with the sums
	reduced over the MPI ranks, so every rank gets the same value.

	Energy as defined in Eivazi, H., Le Clainche, S., Hoyas, S. and Vinuesa, R.
	(2022), Towards extraction of orthogonal and parsimonious non-linear modes from
	turbulent flows, Expert Systems with Applications, 202, 117038,
	doi: 10.1016/j.eswa.2022.117038.

	Args:
		original (np.ndarray): Local part of the original data.
		rec (np.ndarray): Local part of the reconstructed data, with the shape of original.

	Returns:
		float: Energy fraction E.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	p = cp if type(original) is cp.ndarray else np
	# Compute local sums
	local_num = p.sum((original - rec) ** 2)
	local_den = p.sum(original ** 2)

	# Use Allreduce to compute global sums and make them available on all ranks
	global_num = mpi_reduce(local_num,op='sum',all=True)
	global_den = mpi_reduce(local_den,op='sum',all=True)

	# Compute Ek (this will be identical on all ranks)
<<<<<<< HEAD
	return 1 - global_num / global_den
=======
	return float(1 - global_num / global_den) # python float, as the compiled build
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
