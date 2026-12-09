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
<<<<<<< HEAD
	When performing POD of several variables simultaneously, this function separates the spatial modes from each of the variables.
	
	Args:
		L (np.ndarray): modal energy spectra
		P (np.ndarray): SPOD spatial modes
		ivar (int): ID of the variable i. e., position in which it was concatenated to the rest of data (min=1, max=number of concatenated variables)
		npoints (int): number of points in the domain per variable
		iblock (int, optional): block ID which we want to extract the modes from.
		modes (list, optional): list containing the id of the modes to separate (default ``[]``).
		reshape (bool, optional): if true the output will be given as ``(len(modes)*npoints,)``
			if not it the result will be (npoints, len(modes)) (default `` True``).
	
=======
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

>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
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
<<<<<<< HEAD
	Store SPOD results in serial or parallel according to the partition used to compute the SPOD. It will be saved on a h5 file.
	
	Args:
		fname (str): path to the .h5 file in which the SPOD will be saved
		L (np.ndarray): modal energy
		P (np.ndarray): SPOD spatial modes
		f (np.ndarray): modes frequencies
		ptable (PartitionTable): partition table used to compute the SPOD
		nvars (int, optional): number of concatenated variables when computing the SPOD (default ``1``)
		pointData (bool, optional): bool to specify if the SPOD was performed either on point data or cell data (default ``True``)
		mode (str, optional): mode in which the HDF5 file is opened, 'w' stands for write mode and 'a' stands for append mode. Write mode will overwrite the file and append mode will add the informaiton at the end of the current file, choose with great care what to do in your case (default ``w``).
=======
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
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	io.h5_save_SPOD(fname,gpu_to_cpu(L),gpu_to_cpu(P),gpu_to_cpu(f),ptable,nvars=nvars,pointData=pointData,mode=mode,A=gpu_to_cpu(A) if A is not None else None)


@cr('SPOD.load')
def load(fname:str,vars:list=['L','P','f'],nmod:int=-1,ptable:PartitionTable=None):
	r'''
<<<<<<< HEAD
	Load SPOD results from a .h5 file in serial or parallel according to the partition used to compute the SPOD.
	
	Args:
		fname (str): path to the .h5 file in which the SPOD was saved
		vars (list): list of variables to load. The following notation, consistent with the save function, is used,
			'L': modes energy
			'P': spatial modes
			'f': modes frequency
		the default option is to load them all, but it is not recommended to load the spatial modes if they are not going to be used during the rest of the script.
		nmod (int, optional): number of modes to load. By default it will load all the saved modes (default, ``-1``)
		ptable (PartitionTable, optional): partition table to use when loading the data (default ``None``).
	
	Returns:
		list[np.ndarray] : List with the arrays of the requested variables.
=======
	Load SPOD results from an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the .h5 file.
		vars (list, optional): Variables to load: ``'L'`` modal energy, ``'P'`` modes, ``'f'`` frequencies and ``'A'`` block expansion coefficients, if they were saved (default: ``['L','P','f']``).
		nmod (int, optional): Number of modes (frequencies) of P and A to load; -1 loads them all (default: ``-1``).
		ptable (PartitionTable, optional): Partition table to read the modes with; the one in the file when None (default: ``None``).

	Returns:
		list: The requested arrays, in the order L, P, f, A (as returned by :func:`run`).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	return io.h5_load_SPOD(fname,vars,nmod,ptable)

