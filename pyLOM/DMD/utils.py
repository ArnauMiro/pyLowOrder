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
from ..utils     import cr_nvtx as cr, gpu_to_cpu, raiseError
from .wrapper     import reconstruction_jovanovic


@cr('DMD.extract_modes')
def extract_modes(Phi,ivar,npoints,real=True,modes=[],reshape=True):
<<<<<<< HEAD
	'''
	Extract modes for a certain variables.

	Args:
		Phi (np.ndarray or cp.ndarray) : DMD modes.
		ivar (int): Variable to extract.
		npoints (int): Number of points of the mesh.
		real (bool, optional) : If ``True`` (as default) returns the real part
			of the modes, otherwise the imaginary part.
		modes (list, optional) : List of modes to extract. The default is the
			empty list.
		reshape (bool, optional) : If ``True`` (as default) returns the output
			as a vector, otherwise the modes form the columns of the return
			matrix.

	Returns:
		np.ndarray:
			Requested modes.
=======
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
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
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
<<<<<<< HEAD
	'''
	Store DMD variables in serial or parallel
	according to the partition used to compute the DMD.

	Args:
		fname (str) : File name.
		muReal (np.ndarray or cp.ndarray) : Real part of the eigenvalues.
		muImag (np.ndarray or cp.ndarray) : Imaginary part of the eigenvalues.
		Phi (np.ndarray or cp.ndarray) : DMD modes.
		bJov (np.ndarray or cp.ndarray) : Amplitude of the DMD modes.
		ptable (pyLOM.PartitionTable) : Partition table.
		nvars (int, optional) : Number of variables of the field.
		pointData (bool, optional) : ``True`` if the data corresponds to the
			nodes of the mesh, ``False`` if it corresponds to the cells.
		mode (str, optional) : Writing mode. Set to ``'a'`` to append to another
			hdf file. Then no partition table will be saved.
=======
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
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	io.h5_save_DMD(fname,gpu_to_cpu(muReal),gpu_to_cpu(muImag),gpu_to_cpu(Phi),gpu_to_cpu(bJov),ptable,nvars=nvars,pointData=pointData,mode=mode)


@cr('DMD.load',color='blue')
def load(fname,vars=['Phi','mu','bJov','delta','omega'],nmod=-1,ptable=None):
<<<<<<< HEAD
	'''
	Load DMD variables in serial or parallel
	according to the partition used to compute the DMD.

	Args:
		fname (str) : File name.
		vars (list, optional) : List of strings to be loaded.
		nmod (int, optional) : Apparently unused argument.
		ptable (pyLOM.PartitionTable, optional) : If given, the parition table
			will not be loaded from the file.

	Returns:
		list[np.ndarray]:
			List with the arrays of the requested variables.
=======
	r'''
	Load DMD results from an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the .h5 file.
		vars (list, optional): Variables to load: ``'Phi'`` modes, ``'mu'`` eigenvalues (returned as real and imaginary parts) and ``'bJov'`` amplitudes; other names are ignored (default: ``['Phi','mu','bJov','delta','omega']``).
		nmod (int, optional): Number of modes to load; -1 loads them all (default: ``-1``).
		ptable (PartitionTable, optional): Partition table to read the modes with; the one in the file when None (default: ``None``).

	Returns:
		list: The requested arrays: Phi, then muReal and muImag, then bJov.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	return io.h5_load_DMD(fname,vars,nmod,ptable)


@cr('DMD.hankel')
def hankel(X,d=1):
	r'''
	Time delay (Hankel) embedding of a snapshot matrix.

	Block j of the result holds the snapshots shifted by j steps, so column k is
	[x_k; x_{k+1}; ...; x_{k+d-1}]. In parallel each rank stacks its own rows,
	so the row order differs from a global stacking; the singular values, the
	right singular vectors and the DMD eigenvalues do not depend on it. For
	several datasets, embed each one on its own before DMD.runMulti, so the
	delays never cross two datasets.

	Args:
		X (np.ndarray): Local rows of the snapshot matrix (M,N).
		d (int, optional): Number of delays, 1 <= d <= N; d = 1 returns X (default: ``1``).

	Returns:
		np.ndarray: Embedded matrix (M*d,N-d+1).
	'''
	p = cp if type(X) is cp.ndarray else np
	n = X.shape[1]
	if d < 1 or d > n: raiseError(f'DMD.hankel: the number of delays d = {d} must be between 1 and the number of snapshots {n}.')
	if d == 1: return X
	return p.vstack([X[:,j:n-d+1+j] for j in range(d)])

@cr('DMD.unhankel')
def unhankel(H,d=1,full=False):
	r'''
	Undo the time delay embedding of hankel.

	Returns the first block of H, whose column k is x_k. The blocks are not
	averaged: block j is shifted j steps in time, so an average would mix
	different instants.

	Args:
		H (np.ndarray): Local rows of the embedded matrix (M*d,K).
		d (int, optional): Number of delays used in hankel (default: ``1``).
		full (bool, optional): Also append the last d-1 snapshots, taken from blocks 1 to d-1 of the last column, so the result of hankel gives back all its N snapshots (default: ``False``).

	Returns:
		np.ndarray: Snapshots (M,K), or (M,K+d-1) when full is True.
	'''
	p = cp if type(H) is cp.ndarray else np
	if d < 1 or H.shape[0] % d != 0: raiseError(f'DMD.unhankel: the number of rows {H.shape[0]} is not a multiple of the number of delays d = {d}.')
	if d == 1: return H
	m = H.shape[0]//d
	X = H[:m]
	if full:
		X = p.hstack([X,p.stack([H[j*m:(j+1)*m,-1] for j in range(1,d)],axis=1)])
	return p.ascontiguousarray(X)

@cr('DMD.forecast')
def forecast(Phi,muReal,muImag,bJov,t,X_mean=None,d=1):
	r'''
	Reconstruct or forecast the snapshots from the DMD modes.

	Computes reconstruction_jovanovic at the instants t, adds the mean and
	undoes the time delay embedding. The time counts steps from the first
	snapshot passed to run: the training covers t = 0, ..., N-1 and a forecast
	of Nf steps uses t = N, ..., N+Nf-1. With delays, t still indexes the
	original snapshots, since the first block of column k is x_k. For
	runMulti, use the amplitudes of the dataset and its mean (or the global
	mean with mean='global').

	Args:
		Phi (np.ndarray): Local rows of the modes (M*d,K).
		muReal (np.ndarray): Real part of the eigenvalues (K,).
		muImag (np.ndarray): Imaginary part of the eigenvalues (K,).
		bJov (np.ndarray): Amplitudes (K,).
		t (np.ndarray): Instants to reconstruct, in time steps (Nt,).
		X_mean (np.ndarray, optional): Temporal mean of the matrix passed to run (the embedded one when d > 1), when run removed it; nothing is added when None (default: ``None``).
		d (int, optional): Number of delays used in hankel (default: ``1``).

	Returns:
		np.ndarray: Local rows of the snapshots (M,Nt).
	'''
	p = cp if type(muReal) is cp.ndarray else np
	# The compiled reconstruction needs t contiguous and in the dtype of the eigenvalues
	t = p.ascontiguousarray(t,dtype=muReal.dtype)
	Z = reconstruction_jovanovic(Phi,muReal,muImag,t,bJov)
	if X_mean is not None: Z += X_mean.reshape(-1,1)
	return unhankel(Z,d)
