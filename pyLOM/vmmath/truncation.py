#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - truncation.
#
# Last rev: 17/12/2026
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from .maths      import vector_norm, vector_sum
from ..utils     import cr_nvtx as cr, mpi_reduce


def compute_truncation_residual(S, r):
	r'''
	Number of modes to keep for a target residual or energy fraction.

	Args:
		S (np.ndarray): Singular values, in decreasing order (N,).
		r (float): Truncation criterion, with -1 <= r < 1. If r > 0 it is the target residual: the modes are kept while the norm of the singular values left out, relative to the norm of all of them, is at least r. If r < 0, abs(r) is the fraction of the cumulative sum of the singular values to retain.

	Returns:
		int: Number of modes to keep.
	'''
	p = cp if type(S) is cp.ndarray else np
	if r > 0:
		# Norm of the singular values from each one on, relative to the norm of all of them:
		# the modes are kept up to the first one below r
		below = p.sqrt(p.cumsum(S[::-1]**2)[::-1])/vector_norm(S,0) < r
		# Return the modes before the first one below r, e.g. S = [3,2,1], r = 0.4 gives 2;
		# all of them when none is below r (r smaller than the last relative norm)
		return int(p.argmax(below)) if bool(below.any()) else S.shape[0]
	# Cumulative fraction of the sum of the singular values: the modes are kept up to
	# the first one above abs(r), included
	above = p.cumsum(S/vector_sum(S,0)) > abs(r)
	# Return the modes up to the first one above abs(r), e.g. S = [3,2,1], r = -0.7 gives 2;
	# all of them when none is above abs(r) (roundoff with r = -1)
	return int(p.argmax(above))+1 if bool(above.any()) else S.shape[0]

@cr('math.local_energy')
def local_energy(original, rec):
	r'''
	Fraction of the energy captured by a reconstruction, on local data only.

	Computes ``E = 1 - sum(|original - rec|^2) / sum(|original|^2)`` with the data of this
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
	'''
	p = cp if type(original) is cp.ndarray else np
	# Compute local sums
	# Squared moduli, so complex data gives |original - rec|^2
	local_num = p.sum(p.abs(original - rec)**2)
	local_den = p.sum(p.abs(original)**2)

	# Compute Ek (this will be identical on all ranks)
	return float(1 - local_num / local_den) # python float, as the compiled build

@cr('math.energy')
def energy(original, rec):
	r'''
	Fraction of the energy captured by a reconstruction, over all the ranks.

	Computes ``E = 1 - sum(|original - rec|^2) / sum(|original|^2)``, with the sums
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
	'''
	p = cp if type(original) is cp.ndarray else np
	# Compute local sums
	# Squared moduli, so complex data gives |original - rec|^2
	local_num = p.sum(p.abs(original - rec)**2)
	local_den = p.sum(p.abs(original)**2)

	# Use Allreduce to compute global sums and make them available on all ranks
	global_num = mpi_reduce(local_num,op='sum',all=True)
	global_den = mpi_reduce(local_den,op='sum',all=True)

	# Compute Ek (this will be identical on all ranks)
	return float(1 - global_num / global_den) # python float, as the compiled build
