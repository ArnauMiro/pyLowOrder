#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# DMD general utilities.
#
# Last rev: 27/01/2023
from __future__ import print_function, division

import numpy as np

from ..utils.gpu import cp
from ..          import inp_out as io
from ..utils     import cr_nvtx as cr, gpu_to_cpu


@cr('DMD.extract_modes')
def extract_modes(Phi,ivar,npoints,real=True,modes=[],reshape=True):
	r'''
	Real or imaginary part of the DMD modes of one variable from a decomposition of several stacked variables.

	The variables are interleaved point by point: the rows of point p are
	nvars*p, ..., nvars*p + nvars - 1.

	Args:
		Phi (np.ndarray): Modes (nvars*npoints,K).
		ivar (int): Position of the variable among the stacked ones, from 1.
		npoints (int): Number of points of each variable.
		real (bool, optional): Extract the real part; the imaginary part when False (default: ``True``).
		modes (list, optional): Modes to extract, from 1; all of them when empty (default: ``[]``).
		reshape (bool, optional): Return the modes interleaved in one vector (len(modes)*npoints,) instead of a matrix (npoints,len(modes)) (default: ``True``).

	Returns:
		np.ndarray: Real or imaginary part of the modes of the variable.
	'''
	p = cp if type(Phi) is cp.ndarray else np
	nvars = Phi.shape[0]//npoints
	# Define modes to extract
	if len(modes) == 0: modes = p.arange(1,Phi.shape[1]+1,dtype=p.int32)
	# Allocate output array
	out =p.zeros((npoints,len(modes)),p.double if Phi.dtype == p.complex128 else p.float32)
	for i,m in enumerate(modes):
		out[:,i] = Phi[ivar-1:nvars*npoints:nvars,m-1].real if real else Phi[ivar-1:nvars*npoints:nvars,m-1].imag
	# Return reshaped output
	return out.reshape((len(modes)*npoints,),order='C') if reshape else out


@cr('DMD.save',color='blue')
def save(fname,muReal,muImag,Phi,bJov,ptable,nvars=1,pointData=True,mode='w'):
	r'''
	Save DMD results to an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the .h5 file.
		muReal (np.ndarray): Real part of the eigenvalues (K,).
		muImag (np.ndarray): Imaginary part of the eigenvalues (K,).
		Phi (np.ndarray): Local rows of the modes (M,K).
		bJov (np.ndarray): Amplitudes (K,).
		ptable (PartitionTable): Partition table used to compute the decomposition.
		nvars (int, optional): Number of variables stacked in the data (default: ``1``).
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		mode (str, optional): Mode to open the file, ``'w'`` to overwrite it or ``'a'`` to add to it; in append mode the partition table is not saved again (default: ``'w'``).
	'''
	io.h5_save_DMD(fname,gpu_to_cpu(muReal),gpu_to_cpu(muImag),gpu_to_cpu(Phi),gpu_to_cpu(bJov),ptable,nvars=nvars,pointData=pointData,mode=mode)


@cr('DMD.load',color='blue')
def load(fname,vars=['Phi','mu','bJov','delta','omega'],nmod=-1,ptable=None):
	r'''
	Load DMD results from an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the .h5 file.
		vars (list, optional): Variables to load: ``'Phi'`` modes, ``'mu'`` eigenvalues (returned as real and imaginary parts) and ``'bJov'`` amplitudes; other names are ignored (default: ``['Phi','mu','bJov','delta','omega']``).
		nmod (int, optional): Number of modes to load; -1 loads them all (default: ``-1``).
		ptable (PartitionTable, optional): Partition table to read the modes with; the one in the file when None (default: ``None``).

	Returns:
		list: The requested arrays: Phi, then muReal and muImag, then bJov.
	'''
	return io.h5_load_DMD(fname,vars,nmod,ptable)
