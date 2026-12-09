#!/usr/bin/env python
#
# pyLOM, utils.
#
# GPU setup routines
#
# Last rev: 26/11/2026
from __future__ import print_function, division

import numpy as np

from .mpi    import MPI_RANK
from .errors import raiseWarning

# cupy can be installed on a machine without a usable GPU (e.g., a CPU runner).
# getDeviceCount raises when there is no driver; with no driver or no device
# pyLOM runs on the CPU, as if cupy was not installed.
try:
	import cupy as cp
	GPU_AVAILABLE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
	GPU_AVAILABLE = False

if GPU_AVAILABLE:
	def gpu_device(id=MPI_RANK,gpu_per_node=4):
<<<<<<< HEAD
		'''
		Setup the GPU to be used.

		Args:
			id: The MPI Rank.
			gpu_per_node: The number of GPUs available per node.
=======
		r'''
		Select the GPU of this rank; without cupy it only warns.

		Args:
			id (int, optional): Rank, used to pick the GPU id % gpu_per_node (default: the MPI rank).
			gpu_per_node (int, optional): Number of GPUs per node (default: ``4``).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		local_id = int(id%gpu_per_node)
		cp.cuda.Device(local_id).use()

	def gpu_warmup():
		r'''Run small products, QR and SVD on the GPU to set up the CUDA context; does nothing without cupy.'''
		# matmul
		A = cp.array([
			[1 , 1, 1],
			[-5, 2, 4],
			[1 , 5, 3],
			[4 , 3, 8],
			[6 , 4, 2]], 
		cp.float32, order = 'C')
		B = cp.array([
			[1 , 1, 1, 2],
			[-5, 2, 4, 5],
			[1 , 5, 3, 4]], 
		cp.float32, order = 'C')
		C = cp.matmul(A,B)
		# QR and SVD
		A = cp.array([[1,2],[3,4],[5,6],[7,8]],dtype=cp.float32,order='C')
		Q,R   = cp.linalg.qr(A)
		U,S,V = cp.linalg.svd(A)
		# matmul, QR and SVD - bigger size
		A = cp.random.rand(1000,100).astype(np.float32)
		B = cp.random.rand(100,1000).astype(np.float32)
		C = cp.matmul(A,B)
		Q,R   = cp.linalg.qr(A)
		U,S,V = cp.linalg.svd(A)

	def gpu_to_cpu(X):
<<<<<<< HEAD
		'''
		Move an array from GPU to CPU.

		Args:
			X (np.ndarray or cp.ndarray): The array to return.

		Returns:
			numpy.ndarray:
				Converted array on host memory.
				
=======
		r'''
		Move an array to the CPU.

		Args:
			X (np.ndarray or cupy.ndarray): Array.

		Returns:
			np.ndarray: X on the CPU; X itself if it already was there.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		return cp.asnumpy(X) if type(X) is cp.ndarray else X

	def cpu_to_gpu(X):
<<<<<<< HEAD
		'''
		Move an array from GPU to CPU.

		Args:
			X (np.ndarray or cp.ndarray): The array to return.

		Returns:
			cupy.ndarray:
				Converted array on selected device.
=======
		r'''
		Move an array to the GPU; without cupy it returns the array unchanged.

		Args:
			X (np.ndarray): Array.

		Returns:
			cupy.ndarray: X on the GPU; X itself if it already was there or cupy is not available.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		return cp.asarray(X) if type(X) is not cp.ndarray else X
	
	def ascontiguousarray(X):
<<<<<<< HEAD
		'''
		Returns a C-contiguous array.

		Args:
			X (np.ndarray or cp.ndarray): The array to return.

		Returns:
			np.ndarray or cp.ndarray:
				``X`` if no copy is required, otherwise a copy of ``X``.
=======
		r'''
		Contiguous copy of an array on its own device, if it is not contiguous already.

		Args:
			X (np.ndarray or cupy.ndarray): Array.

		Returns:
			np.ndarray or cupy.ndarray: C contiguous array.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		p = cp if type(X) is cp.ndarray else np
		return p.ascontiguousarray(X)
	
	def from_dlpack(X):
<<<<<<< HEAD
		'''
		Returns from_dlpack from the cupy package.

		Args:
			X : Array

		Returns:
			cp.from_dlpack(X)
=======
		r'''
		Array from an object that supports DLPack, such as a torch tensor.

		With cupy the array stays on the GPU; without it a numpy array is returned,
		copied to the CPU first if needed.

		Args:
			X (object): Object with __dlpack__ and __dlpack_device__.

		Returns:
			np.ndarray or cupy.ndarray: The array.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		return cp.from_dlpack(X)

else:
	import numpy as cp

	def gpu_device(id=MPI_RANK,gpu_per_node=4):
<<<<<<< HEAD
		'''
		Setup the GPU to be used.

		Args:
			id: The MPI Rank.
			gpu_per_node: The number of GPUs available per node.
=======
		r'''
		Select the GPU of this rank; without cupy it only warns.

		Args:
			id (int, optional): Rank, used to pick the GPU id % gpu_per_node (default: the MPI rank).
			gpu_per_node (int, optional): Number of GPUs per node (default: ``4``).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		raiseWarning('cupy not available! GPU version deactivated!')

	def gpu_warmup():
		r'''Run small products, QR and SVD on the GPU to set up the CUDA context; does nothing without cupy.'''
		pass

	def gpu_to_cpu(X):
<<<<<<< HEAD
		'''
		Move an array from GPU to CPU.

		Args:
			X (np.ndarray or cp.ndarray): The array to return.

		Returns:
			numpy.ndarray:
				Converted array on host memory.
				
=======
		r'''
		Move an array to the CPU.

		Args:
			X (np.ndarray or cupy.ndarray): Array.

		Returns:
			np.ndarray: X on the CPU; X itself if it already was there.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		return X

	def cpu_to_gpu(X):
<<<<<<< HEAD
		'''
		Move an array from GPU to CPU.

		Args:
			X (np.ndarray or cp.ndarray): The array to return.

		Returns:
			cupy.ndarray:
				Converted array on selected device.
=======
		r'''
		Move an array to the GPU; without cupy it returns the array unchanged.

		Args:
			X (np.ndarray): Array.

		Returns:
			cupy.ndarray: X on the GPU; X itself if it already was there or cupy is not available.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		return X

	def ascontiguousarray(X):
<<<<<<< HEAD
		'''
		Returns a C-contiguous array.

		Args:
			X (np.ndarray or cp.ndarray): The array to return.

		Returns:
			np.ndarray or cp.ndarray:
				``X`` if no copy is required, otherwise a copy of ``X``.
=======
		r'''
		Contiguous copy of an array on its own device, if it is not contiguous already.

		Args:
			X (np.ndarray or cupy.ndarray): Array.

		Returns:
			np.ndarray or cupy.ndarray: C contiguous array.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		return np.ascontiguousarray(X)

	def from_dlpack(X):
<<<<<<< HEAD
		'''
		Returns from_dlpack from the cupy package.

		Args:
			X : Array

		Returns:
			cp.from_dlpack(X)
		'''
		return X
=======
		r'''
		Array from an object that supports DLPack, such as a torch tensor.

		With cupy the array stays on the GPU; without it a numpy array is returned,
		copied to the CPU first if needed.

		Args:
			X (object): Object with __dlpack__ and __dlpack_device__.

		Returns:
			np.ndarray or cupy.ndarray: The array.
		'''
		# Device type 1 is the CPU in DLPack, a CUDA tensor has to be copied to the CPU before numpy can read it
		if X.__dlpack_device__()[0] != 1:
			X = X.cpu()
		return np.from_dlpack(X)
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
