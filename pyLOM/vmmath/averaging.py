#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - averaging.
#
# Last rev: 17/12/2026
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from ..utils     import cr_nvtx as cr, raiseError


## Python functions
@cr('math.temporal_mean')
def temporal_mean(X:np.ndarray) -> np.ndarray:
	r'''
	Temporal mean of a snapshot matrix.

	Args:
		X (np.ndarray): Snapshot matrix (m,n), m spatial points and n snapshots.

	Returns:
		np.ndarray: Mean of each row (m,).
	'''
	p = cp if type(X) is cp.ndarray else np
	return p.mean(X,axis=1)

@cr('math.subtract_mean')
def subtract_mean(X:np.ndarray,X_mean:np.ndarray) -> np.ndarray:
	r'''
	Subtract the temporal mean from a snapshot matrix.

	Args:
		X (np.ndarray): Snapshot matrix (m,n).
		X_mean (np.ndarray): Temporal mean (m,).

	Returns:
		np.ndarray: X - X_mean for every snapshot (m,n).
	'''
	p = cp if type(X) is cp.ndarray else np
	return X - p.tile(X_mean,(X.shape[1],1)).T

@cr('math.temporal_variance')
def temporal_variance(X:np.ndarray, X_mean:np.ndarray) -> np.ndarray:
	r'''
	Temporal variance of a snapshot matrix around a given mean.

	Args:
		X (np.ndarray): Snapshot matrix (m,n).
		X_mean (np.ndarray): Temporal mean (m,).

	Returns:
		np.ndarray: Mean of ``|X - X_mean|^2`` over the snapshots (m,), real also for a complex X.
	'''
	p = cp if type(X) is cp.ndarray else np
	# Use the given mean and return shape (m,), as the compiled version does
	# Squared moduli, so a complex X gives a real variance
	return p.mean(p.abs(X - X_mean[:,None])**2,axis=1)

@cr('math.norm_variance')
def norm_variance(X:np.ndarray,X_mean:np.ndarray,X_var:np.ndarray) -> np.ndarray:
	r'''
	Subtract the temporal mean and divide each row by a scale, its temporal variance or its standard deviation.

	Args:
		X (np.ndarray): Snapshot matrix (m,n).
		X_mean (np.ndarray): Temporal mean (m,).
		X_var (np.ndarray): Real scale of each row (m,): its temporal variance, or its square root (the standard deviation).

	Returns:
		np.ndarray: (X - X_mean)/X_var for every snapshot (m,n).
	'''
	p = cp if type(X) is cp.ndarray else np
	if p.iscomplexobj(X_var): raiseError('Scale <X_var> must be real')
	Xnm = subtract_mean(X, X_mean)
	return Xnm/X_var[:,None]