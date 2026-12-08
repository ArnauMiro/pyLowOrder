#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# SPOD general utilities.
#
# Last rev: 17/03/2023
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from ..          import inp_out as io, PartitionTable
from ..utils     import cr_nvtx as cr, gpu_to_cpu, raiseError

@cr('SPOD.extract_modes')
def extract_modes(L:np.ndarray,P:np.ndarray,ivar:int,npoints:int,iblock:int=1,modes:list=[],reshape:bool=True,kind:str='real'):
	r'''
	SPOD modes of one variable and one block from a decomposition of several stacked variables.

	The variables are interleaved point by point: the rows of point p are
	nvars*p, ..., nvars*p + nvars - 1.

	Args:
		L (np.ndarray): Modal energy (nf,nBlks).
		P (np.ndarray): Modes (nvars*npoints*nBlks,nf).
		ivar (int): Position of the variable among the stacked ones, from 1.
		npoints (int): Number of points of each variable.
		iblock (int, optional): Block to extract the modes from, from 1, i. e. the rank of the mode within each frequency, sorted by decreasing energy (default: ``1``).
		modes (list, optional): Modes (frequencies) to extract, from 1; all of them when empty (default: ``[]``).
		reshape (bool, optional): Return the modes interleaved in one vector (len(modes)*npoints,) instead of a matrix (npoints,len(modes)) (default: ``True``).
		kind (str, optional): Part of the mode to return: ``'real'``, ``'imag'``, ``'abs'`` (magnitude) or ``'complex'`` (the mode itself) (default: ``'real'``).

	Returns:
		np.ndarray: Modes of the variable.
	'''
	p = cp if type(L) is cp.ndarray else np
	nblocks = L.shape[1]
	nvars   = P.shape[0]//(npoints*nblocks)
	# Define modes to extract
	if len(modes) == 0: modes = p.arange(1,P.shape[1]+1,dtype=p.int32)
	# Select the form of the mode: the real forms are stored in a real
	# array of the working precision, 'complex' returns the mode verbatim
	if kind == 'complex':
		Pb = P
		out = p.zeros((npoints,len(modes)),P.dtype)
	elif kind == 'real':
		Pb = P.real
		out = p.zeros((npoints,len(modes)),P.real.dtype)
	elif kind == 'imag':
		Pb = P.imag
		out = p.zeros((npoints,len(modes)),P.real.dtype)
	elif kind == 'abs':
		Pb = p.abs(P)
		out = p.zeros((npoints,len(modes)),P.real.dtype)
	else:
		raiseError(f'Unknown kind <{kind}>, it must be real, imag, abs or complex')
	# Extract the block
	Pb = Pb[(iblock-1)*nvars*npoints:iblock*nvars*npoints]
	# Column i holds the i-th requested mode, as in POD and DMD
	for i,m in enumerate(modes):
		out[:,i] = Pb[ivar-1:nvars*npoints:nvars,m-1]
	# Return reshaped output
	return out.reshape((len(modes)*npoints,),order='C') if reshape else out


@cr('SPOD.save')
def save(fname:str,L:np.ndarray,P:np.ndarray,f:np.ndarray,ptable:PartitionTable,nvars:int=1,pointData:bool=True,mode:str='w',A:np.ndarray=None):
	r'''
	Save SPOD results to an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the .h5 file.
		L (np.ndarray): Modal energy (nf,nBlks).
		P (np.ndarray): Local rows of the modes (M*nBlks,nf).
		f (np.ndarray): Frequencies (nf,).
		ptable (PartitionTable): Partition table used to compute the decomposition.
		nvars (int, optional): Number of variables stacked in the data (default: ``1``).
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		mode (str, optional): Mode to open the file, ``'w'`` to overwrite it or ``'a'`` to add to it; in append mode the partition table is not saved again (default: ``'w'``).
		A (np.ndarray, optional): Block expansion coefficients (nBlks*nBlks,nf), needed by :func:`reconstruct`; not saved when None (default: ``None``).
	'''
	io.h5_save_SPOD(fname,gpu_to_cpu(L),gpu_to_cpu(P),gpu_to_cpu(f),ptable,nvars=nvars,pointData=pointData,mode=mode,A=gpu_to_cpu(A) if A is not None else None)


@cr('SPOD.load')
def load(fname:str,vars:list=['L','P','f'],nmod:int=-1,ptable:PartitionTable=None):
	r'''
	Load SPOD results from an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the .h5 file.
		vars (list, optional): Variables to load: ``'L'`` modal energy, ``'P'`` modes, ``'f'`` frequencies and ``'A'`` block expansion coefficients, if they were saved (default: ``['L','P','f']``).
		nmod (int, optional): Number of modes (frequencies) of P and A to load; -1 loads them all (default: ``-1``).
		ptable (PartitionTable, optional): Partition table to read the modes with; the one in the file when None (default: ``None``).

	Returns:
		list: The requested arrays, in the order L, P, f, A (as returned by :func:`run`).
	'''
	return io.h5_load_SPOD(fname,vars,nmod,ptable)