#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# GAVI (Geometry Agnostic Variational-autoencoders Integration) general utilities.
#
# Eiximeno, B., A., Miró, A., Kutz, J. N., Rodriguez, I., & Lehmkuhl, O. (2025). 
# On the integration of geometry agnostic variational-autoencoders into large-scale SVD based models. 
# Computers & Fluids, 302, 106797. https://doi.org/10.1016/j.compfluid.2025.106797
#
# Last rev: 10/12/2026
#
# Precision: the data keeps the precision it was given (create_dataset computes the
# scaling statistics in it) and is converted to the network's own dtype when it enters a
# VAE, an autoencoder or a decoder. The network's dtype is the dtype of its weights:
# float32 by default, float64 if the network is built after
# torch.set_default_dtype(torch.float64). load_vae_R restores the dtype the weights were
# saved with.

import numpy as np
import torch

from ..                   import get_device
from ..dataset            import Dataset
from ...partition_table   import PartitionTable
from ...utils.cr          import cr
from ...utils.errors      import raiseWarning
from ...utils.gpu         import gpu_to_cpu, cpu_to_gpu
from ...inp_out.io_h5     import h5_save_QR, h5_load_QR, h5_load_compressed
from ...vmmath.truncation import energy as math_energy


def _as(x,dtype,device):
	r'''
	Convert data to a torch tensor.

	Args:
		x (np.ndarray or torch.Tensor): Data.
		dtype (torch.dtype): Data type of the tensor.
		device (torch.device): Device of the tensor.
	'''
	return torch.as_tensor(x, dtype=dtype, device=device)


def _same_precision(*arrays):
	r'''
	Return the arrays in one dtype for the compiled routines, which accept float32
	or float64 but not both at once: float32 if any of them is float32, otherwise
	their common dtype. Arrays already in that dtype are not copied.
	'''
	dtype = np.float32 if any(a.dtype == np.float32 for a in arrays) else np.result_type(*[a.dtype for a in arrays])
	return tuple(a.astype(dtype, copy=False) for a in arrays)


@cr('GAVI.save_QR')
def save(fname:str,Q:np.ndarray,B:np.ndarray,ptable:PartitionTable,pointData:bool=True,mode:str='w'):
	r'''
	Store the QR factorization results in serial or parallel, according to the partition used to compute it, in an h5 file.

	Args:
		fname (str): Path to the .h5 file.
		Q (np.ndarray): Q matrix to save.
		B (np.ndarray): B (R) matrix to save.
		ptable (PartitionTable): Partition table used to compute the QR.
		pointData (bool, optional): Whether the QR was computed on point data (``True``) or cell data (``False``) (default: ``True``).
		mode (str, optional): Mode in which the h5 file is opened, ``'w'`` to write (overwrites the file) or ``'a'`` to append (default: ``'w'``).
	'''
	h5_save_QR(fname,gpu_to_cpu(Q),None,gpu_to_cpu(B),ptable,nvars=1,pointData=pointData,mode=mode)

@cr('GAVI.load_QR')
def load(fname:str,vars:list=['Q','B'],ptable:PartitionTable=None):
	r'''
	Load the QR factorization results in serial or parallel, according to the given partition.

	Args:
		fname (str): Path to the .h5 file.
		vars (list, optional): Names of the arrays to load (default: ``['Q','B']``).
		ptable (PartitionTable, optional): Partition table to load the data with (default: ``None``).

	Returns:
		list: The requested arrays (np.ndarray).
	'''
	return h5_load_QR(fname,vars,ptable=ptable)

@cr('GAVI.load_compressed')
def load_compressed(fname:str, ptable:PartitionTable, nelxAE:int=1, basedir:str='./'):
	r'''
	Load the compressed data of the Q arrays and move the needed values to the GPU, if available.

	Args:
		fname (str): Name of the file to load.
		ptable (PartitionTable): Partition table used to decompress (that of the visualization mesh).
		nelxAE (int, optional): Number of mesh elements compressed by each autoencoder (default: ``1``).
		basedir (str, optional): Folder where the compressed file is located (default: ``'./'``).

	Returns:
		tuple: Mean and standard deviation arrays on the CPU (np.ndarray), weights and biases of the decoder on the GPU (torch.Tensor), and Q and B of the latent spaces on the GPU, if available (cp.ndarray).
	'''
	Qmeans, Qstds, weights, biases, Q, B = h5_load_compressed(fname, basedir, ptable, nelxAE)
	return Qmeans, Qstds, torch.tensor(weights, device=get_device()), torch.tensor(biases, device=get_device()), cpu_to_gpu(Q), cpu_to_gpu(B)

@cr('GAVI.create_dataset')
def create_dataset(data:tuple,scale:str='max',device:torch.device=None,scaler=None):
	r'''
	Create the pyLOM.NN dataset for neural network training of the GAVI autoencoders.

	Args:
		data (tuple): Data matrices (number of modes, number of samples), one per variable.
		scale (str, optional): ``'max'`` (single global maximum, recommended for the R autoencoder), ``'maxchan'`` (one maximum per variable), ``'meanstd'`` (recommended for the Q autoencoder), or ``None`` for no scaling (default: ``'max'``).
		device (torch.device, optional): Device on which the data is loaded (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
		scaler (object, optional): A scaler previously returned by this function. When given, it is applied rather than refitted: use this for validation and test splits so that no statistic is estimated on held out data (default: ``None``).

	Returns:
		tuple[Dataset, object]: pyLOM.NN.Dataset with the scaled data, and the scaler used.
	'''
	device   = get_device(device)
	# Generate a matrix from tupled data
	nchannel = len(data)
	# matrix (torch.Tensor): data matrix that will be added to the dataset with shape (number of modes, number of variables, number of samples).
	# The data keeps its own precision, the scaling statistics are computed in it and the model converts to its dtype later
	matrix   = torch.stack([torch.as_tensor(data[ichannel], device=device) for ichannel in range(nchannel)], dim=1)
	# Scaling
	if scale is None or scale == 'none':
		matsca, scaler_out = matrix, None
	elif scale == 'max':
		s          = _as(scaler,matrix.dtype,device) if scaler is not None else torch.max(torch.abs(matrix))
		matsca     = matrix/s
		scaler_out = s
	elif scale == 'maxchan':
		s          = _as(scaler,matrix.dtype,device) if scaler is not None else torch.amax(torch.abs(matrix), dim=(0,2))
		matsca     = matrix/s.view(1,-1,1)
		scaler_out = s
	elif scale == 'meanstd':
		if scaler is not None:
			sc         = _as(scaler,matrix.dtype,device)
			mean, std  = sc[:,0], sc[:,1]
		else:
			mean = matrix.mean(dim=(0,2))
			std  = matrix.std(dim=(0,2), correction=0) # divide by n, like np.std
		matsca     = (matrix - mean.view(1,-1,1))/std.view(1,-1,1)
		scaler_out = torch.stack((mean, std), dim=1)
	else:
		matsca, scaler_out = matrix, None
		raiseWarning('Scaling method "%s" not implemented, setting scaler to None and adding the non-scaled data to the dataset' % str(scale))

	return Dataset(tuple(matsca[:, i, :] for i in range(nchannel)), mesh_shape=(matsca.shape[0],), snapshots_by_column=True, squeeze_last_dim=False), scaler_out

@cr('GAVI.energy')
def energy(dataset:Dataset,reconstructed:np.array,channel:int):
	r'''
	Compute the energy recovered by the reconstructed data.

	Args:
		dataset (Dataset): pyLOM.NN.Dataset containing the original data.
		reconstructed (np.ndarray): Reconstructed data.
		channel (int): Channel to compute the energy from.

	Returns:
		float: Energy kept by the reconstruction.
	'''
	# The compiled routine needs C-contiguous arrays (both inputs are transposed views) of one dtype
	return math_energy(*_same_precision(np.ascontiguousarray(dataset.variables_out[:,channel,:].cpu().numpy().T),np.ascontiguousarray(reconstructed[channel])))
