#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# POD general utilities.
#
# Last rev: 29/10/2021
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from ..          import inp_out as io, PartitionTable
from ..utils     import cr_nvtx as cr, gpu_to_cpu
from ..PCA       import run as pcarun, T2score
from ..vmmath    import fft

@cr('POD.extract_modes')
def extract_modes(U:np.ndarray,ivar:int,npoints:int,modes:list=[],reshape:bool=True):
	r'''
	Spatial modes of one variable from a decomposition of several stacked variables.

	The variables are interleaved point by point: the rows of point p are
	nvars*p, ..., nvars*p + nvars - 1.

	Args:
<<<<<<< HEAD
		U (np.ndarray): POD spatial modes
		ivar (int): ID of the variable, i. e. position in which it was concatenated to the rest of data (min=1, max=number of concatenated variables)
		npoints (int): number of points in the domain per variable
		modes (list, optional): list containing the id of the modes to separate (default ``[]``).
		reshape (bool, optional): if true the output will be given as ``(len(modes)*npoints,)``
			if not it the result will be (npoints, len(modes)) (default `` True``)
=======
		U (np.ndarray): Spatial modes (nvars*npoints,K).
		ivar (int): Position of the variable among the stacked ones, from 1.
		npoints (int): Number of points of each variable.
		modes (list, optional): Modes to extract, from 1; all of them when empty (default: ``[]``).
		reshape (bool, optional): Return the modes interleaved in one vector (len(modes)*npoints,) instead of a matrix (npoints,len(modes)) (default: ``True``).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35

	Returns:
		np.ndarray: Modes of the variable.
	'''
	p = cp if type(U) is cp.ndarray else np
	nvars = U.shape[0]//npoints
	# Define modes to extract
	if len(modes) == 0: modes = p.arange(1,U.shape[1]+1,dtype=p.int32)
	# Allocate output array
	out =p.zeros((npoints,len(modes)),U.dtype)
	for i,m in enumerate(modes):
		out[:,i] = U[ivar-1:nvars*npoints:nvars,m-1]
	# Return reshaped output
	return out.reshape((len(modes)*npoints,),order='C') if reshape else out


@cr('POD.save')
def save(fname:str,U:np.ndarray,S:np.ndarray,V:np.ndarray,ptable:PartitionTable,nvars:int=1,pointData:bool=True,mode:str='w'):
	r'''
	Save POD results to an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the .h5 file.
		U (np.ndarray): Local rows of the spatial modes, or None to skip them.
		S (np.ndarray): Singular values, or None to skip them.
		V (np.ndarray): Temporal coefficients, or None to skip them.
		ptable (PartitionTable): Partition table used to compute the decomposition.
		nvars (int, optional): Number of variables stacked in the data (default: ``1``).
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		mode (str, optional): Mode to open the file, ``'w'`` to overwrite it or ``'a'`` to add to it; in append mode the partition table is not saved again (default: ``'w'``).
	'''
	io.h5_save_POD(fname,gpu_to_cpu(U),gpu_to_cpu(S),gpu_to_cpu(V),ptable,nvars=nvars,pointData=pointData,mode=mode)


@cr('POD.load')
def load(fname:str,vars:list=['U','S','V'],nmod:int=-1,ptable:PartitionTable=None):
	r'''
	Load POD results from an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the .h5 file.
		vars (list, optional): Variables to load, in this order: ``'U'`` spatial modes, ``'S'`` singular values, ``'V'`` temporal coefficients (default: ``['U','S','V']``).
		nmod (int, optional): Number of modes to load; -1 loads them all (default: ``-1``).
		ptable (PartitionTable, optional): Partition table to read the spatial modes with; the one in the file when None (default: ``None``).

	Returns:
		list: The requested arrays, in the order of vars.
	'''
	return io.h5_load_POD(fname,vars,nmod,ptable)

@cr('POD.cluster')
def coherent_modes(V:np.ndarray, time:np.ndarray, divide_variance:bool=False, ncomp:int=1, confidence:bool=0.8):
	r'''
	Split the POD modes into coherent and non coherent ones.

	A PCA of the power spectral densities of the temporal coefficients gives a
	Hotelling T2 score per mode; the modes above the limit are coherent. The method
	is described in Eiximeno, B., Sanchis-Agudo, M., Miro, A., Rodriguez, I.,
	Vinuesa, R. and Lehmkuhl, O. (2025), On deep-learning-based closures for
	algebraic surrogate models of turbulent flows, J. Fluid Mech., 1020, A36,
	doi: 10.1017/jfm.2025.10610.

	Args:
		V (np.ndarray): Temporal coefficients (K,N).
		time (np.ndarray): Instants of the snapshots (N,).
		divide_variance (bool, optional): Divide the spectra by their variance in the PCA (default: ``False``).
		ncomp (int, optional): Number of PCA components in the T2 score (default: ``1``).
		confidence (float, optional): Confidence level of the T2 limit (default: ``0.8``).

	Returns:
		tuple[np.ndarray, float, np.ndarray, np.ndarray]: T2 score of each mode, T2 limit, indices of the coherent modes and indices of the non coherent modes.
	'''

	for ii in range(V.shape[0]):
		Vnmean  = V[ii,:] - np.mean(V[ii,:])
		f1, ps1 = np.array(fft(time.astype(np.double), Vnmean.astype(np.double), equispaced=False))
		if ii == 0:
			power = np.zeros((f1.shape[0],V.shape[0]))
		power[:,ii] = ps1
	T,P = pcarun(power, divide_variance=divide_variance)
	T2, T2_limit = T2score(P, ncomp=ncomp, confidence=confidence)	
	imodes = np.arange(T2.shape[0])

	return T2, T2_limit, imodes[T2>T2_limit], imodes[T2<T2_limit]
