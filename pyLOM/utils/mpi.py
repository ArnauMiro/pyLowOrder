#!/usr/bin/env python
#
# pyLOM, utils.
#
# Parallel MPI routines
#
# Last rev: 17/12/2026
from __future__ import print_function, division

import mpi4py, numpy as np
mpi4py.rc.recv_mprobe = False
from mpi4py import MPI

from .parall import split
from .nvtxp  import nvtxp

MPI_COMM = MPI.COMM_WORLD
MPI_RANK = MPI_COMM.Get_rank()
MPI_SIZE = MPI_COMM.Get_size()
MPI_Status = MPI.Status
MPI_ANY_TAG = MPI.ANY_TAG
MPI_ANY_SOURCE = MPI.ANY_SOURCE

MPI_RDONLY = MPI.MODE_RDONLY
MPI_WRONLY = MPI.MODE_WRONLY
MPI_CREATE = MPI.MODE_CREATE


# Expose functions from MPI library
mpi_create_op = MPI.Op.Create
mpi_wtime     = MPI.Wtime
mpi_file_open = MPI.File.Open

# Element by element, ignoring NaN: the result is NaN only where all the values are NaN
mpi_nanmin = mpi_create_op(lambda v1,v2,dtype : np.fmin(v1,v2),commute=True)
mpi_nanmax = mpi_create_op(lambda v1,v2,dtype : np.fmax(v1,v2),commute=True)
mpi_nansum = mpi_create_op(lambda v1,v2,dtype : np.where(np.isnan(v1),v2,np.where(np.isnan(v2),v1,v1+v2)),commute=True)

# Reduction operations by name
MPI_OPS = {'sum':MPI.SUM,'max':MPI.MAX,'min':MPI.MIN,'nansum':mpi_nansum,'nanmax':mpi_nanmax,'nanmin':mpi_nanmin,'argmin':MPI.MINLOC,'argmax':MPI.MAXLOC}


def mpi_barrier():
	r'''Wait until every rank reaches this point.'''
	MPI_COMM.Barrier()


@nvtxp('mpi_send',color='red')
def mpi_send(f,dest,tag=0):
	r'''
	Send a Python object to another rank.

	Args:
		f (object): Object to send.
		dest (int): Destination rank.
		tag (int, optional): Message tag (default: ``0``).
	'''
	MPI_COMM.send(f,dest,tag=tag)


@nvtxp('mpi_recv',color='red')
def mpi_recv(**kwargs):
	r'''
	Receive a Python object from another rank.

	Args:
		**kwargs: Passed to mpi4py's recv, for example ``source`` and ``tag``.

	Returns:
		object: The received object.
	'''
	return MPI_COMM.recv(**kwargs)


@nvtxp('mpi_sendrecv',color='red')
def mpi_sendrecv(buff,**kwargs):
	r'''
	Send a Python object and receive another one in a single call.

	Args:
		buff (object): Object to send.
		**kwargs: Passed to mpi4py's sendrecv, for example ``dest`` and ``source``.

	Returns:
		object: The received object.
	'''
	return MPI_COMM.sendrecv(buff,**kwargs)


@nvtxp('mpi_scatter',color='red')
def mpi_scatter(sendbuff,root=0,do_split=False):
	r'''
	Scatter a list of objects (one per rank) from a root rank.

	Args:
		sendbuff (object): List with one object per rank, or an array to split by rows when do_split is True; only read on root.
		root (int, optional): Rank that sends (default: ``0``).
		do_split (bool, optional): Split an array by rows with worksplit before scattering it (default: ``False``).

	Returns:
		object: The object of this rank; in serial the whole array when do_split is True, else the only object of the list.
	'''
	if MPI_SIZE > 1:
		return MPI_COMM.scatter(split(sendbuff,root=root),root=root) if do_split else MPI_COMM.scatter(sendbuff,root=root)
	return sendbuff if do_split else sendbuff[0]


@nvtxp('mpi_gather',color='red')
def mpi_gather(sendbuff,root=0,all=False):
	r'''
	Gather arrays or values of all the ranks, joined along the first axis.

	Args:
		sendbuff (np.ndarray or object): Local array, list or value.
		root (int, optional): Rank that receives (default: ``0``).
		all (bool, optional): Give the result to every rank (default: ``False``).

	Returns:
		np.ndarray: The joined arrays on root (or on every rank when all is True), None on the other ranks; in serial an array is returned as it is, and a value or list as an array, as in parallel.
	'''
	if not isinstance(sendbuff,np.ndarray) and not isinstance(sendbuff,list): sendbuff = [sendbuff]
	if MPI_SIZE > 1:
		if all:
			out = MPI_COMM.allgather(sendbuff)
			return np.concatenate(out,axis=0)
		else:
			out = MPI_COMM.gather(sendbuff,root=root)
			return np.concatenate(out,axis=0) if MPI_RANK == root else None
	# As in parallel with one rank: values and lists are joined into an array
	return sendbuff if isinstance(sendbuff,np.ndarray) else np.concatenate([sendbuff],axis=0)


@nvtxp('mpi_alltoallv',color='red')
def mpi_alltoallv(sendbuff,sendcounts):
	r'''
	Send a different number of rows of an array to every rank and receive the rows sent to this rank.

	Args:
		sendbuff (np.ndarray): Rows to send, grouped by destination rank in rank order (nrows,...).
		sendcounts (np.ndarray): Number of rows sent to each rank (MPI_SIZE,).

	Returns:
		np.ndarray: Received rows, grouped by source rank in rank order; sendbuff itself in serial.
	'''
	if MPI_SIZE > 1:
		sendbuff   = np.ascontiguousarray(sendbuff)
		rowsize    = int(np.prod(sendbuff.shape[1:],dtype=np.int64))
		sendcounts = np.asarray(sendcounts,dtype=np.int64)
		recvcounts = np.empty_like(sendcounts)
		MPI_COMM.Alltoall(sendcounts,recvcounts)
		recvbuff   = np.empty((int(recvcounts.sum()),)+sendbuff.shape[1:],dtype=sendbuff.dtype)
		MPI_COMM.Alltoallv([sendbuff,sendcounts*rowsize],[recvbuff,recvcounts*rowsize])
		return recvbuff
	return sendbuff


@nvtxp('mpi_reduce',color='red')
def mpi_reduce(sendbuff,root=0,op='sum',all=False):
	r'''
	Reduce a value or array over all the ranks.

	Args:
		sendbuff (object): Local value or array.
		root (int, optional): Rank that receives (default: ``0``).
		op (str or MPI.Op, optional): Operation: ``'sum'``, ``'max'``, ``'min'``, ``'nansum'``, ``'nanmax'``, ``'nanmin'`` (element by element, ignoring NaN), ``'argmax'``, ``'argmin'`` (on (value, rank) pairs) or an MPI operation (default: ``'sum'``).
		all (bool, optional): Give the result to every rank (default: ``False``).

	Returns:
		object: The reduced value on root (or on every rank when all is True); the local value on the other ranks and in serial.
	'''
	if isinstance(op,str) and op not in MPI_OPS:
		from .errors import raiseError # errors imports this module
		raiseError(f'Reduction operation <{op}> not available, use one of {list(MPI_OPS.keys())}')
	if MPI_SIZE > 1:
		opf = MPI_OPS[op] if isinstance(op,str) else op
		if all:
			return MPI_COMM.allreduce(sendbuff,op=opf)
		else:
			out = MPI_COMM.reduce(sendbuff,op=opf,root=root)
			return out if root == MPI_RANK else sendbuff
	else:
		return sendbuff


@nvtxp('mpi_bcast',color='red')
def mpi_bcast(sendbuff,root=0):
	r'''
	Broadcast a Python object from a root rank.

	Args:
		sendbuff (object): Object to broadcast; only read on root.
		root (int, optional): Rank that sends (default: ``0``).

	Returns:
		object: The broadcast object.
	'''
	return MPI_COMM.bcast(sendbuff,root=root)
