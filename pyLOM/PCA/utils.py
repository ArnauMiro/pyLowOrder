#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# PCA general utilities.
#
# Last rev: 11/04/2025
import numpy as np ## Only for documentation

from scipy.stats import f

from ..utils.gpu import cp
from ..utils.cr  import cr_nvtx as cr


@cr('PCA.T2')
def T2score(P:np.ndarray, ncomp:int=1, confidence:float=0.8):
	r'''
	Summarize the scores over the ncomp and return the limit for the confidence itnerval according to its probabilistic distribution.

	Args:
		P (np.ndarray): scores from PCA.
		ncomp (int, optional): number of components to summarize the scores from (default: ``1``).
		confidence (float, optional): threshold confidence interval for clustering according to the T2 statistic. It is computed as in a F probability distribution (default: ``0.8``).

	Returns:
		[(np.ndarray), float]: T2 scores and clustering threshold.
	'''
	
	p   = cp if type(P) is cp.ndarray else np
	# Hotelling's T2 of each sample (row of P) over the first ncomp components:
	# every component is divided by its own variance (the scores have zero mean)
	m,n = ncomp, P.shape[0]
	var = p.sum(P[:,:m]**2,axis=0)/(n-1)
	T2  = p.sum(P[:,:m]**2/var[None,:],axis=1)

	# Limit from the F distribution with m and n-m degrees of freedom
	f_critical = f.ppf(confidence, dfn=m, dfd=n-m)
	T2_limit   =  (n-1)*m/(n-m)*f_critical

	return T2, T2_limit