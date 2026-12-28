#!/usr/bin/env python
#
# pyLOM, utils.
#
# Parallel MPI routines
#
# Last rev: 28/12/2026
from __future__ import print_function, division

import mpi4py, numpy as np
mpi4py.rc.recv_mprobe = False
from mpi4py import MPI

from .parall import split, worksplit
from .nvtxp  import nvtxp

MPI_COMM = MPI.COMM_WORLD
# Largest message, in bytes, of one mpi_alltoallv call on a rank: MPI counts are C ints
ALLTOALLV_MAX_BYTES = 2**31 - 1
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

# Element by element: MPI.MAX and MPI.MIN fail on arrays with the pickled reduce
mpi_max    = mpi_create_op(lambda v1,v2,dtype : np.maximum(v1,v2),commute=True)
mpi_min    = mpi_create_op(lambda v1,v2,dtype : np.minimum(v1,v2),commute=True)
# Element by element, ignoring NaN: the result is NaN only where all the values are NaN
mpi_nanmin = mpi_create_op(lambda v1,v2,dtype : np.fmin(v1,v2),commute=True)
mpi_nanmax = mpi_create_op(lambda v1,v2,dtype : np.fmax(v1,v2),commute=True)
mpi_nansum = mpi_create_op(lambda v1,v2,dtype : np.where(np.isnan(v1),v2,np.where(np.isnan(v2),v1,v1+v2)),commute=True)

# Reduction operations by name
MPI_OPS = {'sum':MPI.SUM,'max':mpi_max,'min':mpi_min,'nansum':mpi_nansum,'nanmax':mpi_nanmax,'nanmin':mpi_nanmin,'argmin':MPI.MINLOC,'argmax':MPI.MAXLOC}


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
		# MPI counts and displacements are C ints: above 2**31-1 elements on any rank Alltoallv
		# fails (MPI_ERR_ARG). Every rank then sends the rows in blocks of columns small enough
		# for all ranks; every rank must make the same number of calls, hence the maximum.
		maxrows = MPI_COMM.allreduce(max(int(sendcounts.sum()),int(recvcounts.sum()),1),op=MPI.MAX)
		ncols   = max(1,ALLTOALLV_MAX_BYTES//(maxrows*sendbuff.itemsize))
		if ncols >= rowsize:
			MPI_COMM.Alltoallv([sendbuff,sendcounts*rowsize],[recvbuff,recvcounts*rowsize])
		else:
			send2d = sendbuff.reshape((sendbuff.shape[0],rowsize))
			recv2d = recvbuff.reshape((recvbuff.shape[0],rowsize))
			for c0 in range(0,rowsize,ncols):
				c1    = min(c0+ncols,rowsize)
				block = np.empty((recv2d.shape[0],c1-c0),dtype=sendbuff.dtype)
				MPI_COMM.Alltoallv([np.ascontiguousarray(send2d[:,c0:c1]),sendcounts*(c1-c0)],[block,recvcounts*(c1-c0)])
				recv2d[:,c0:c1] = block
		return recvbuff
	return sendbuff


def _mpi_index_ranges(gids):
	r'''
	Ranges of global indices of the ranks: the indices 0 to npointG-1 are split over the ranks with worksplit.

	Collective: every rank must call it.

	Args:
		gids (np.ndarray): Local global indices (n,).

	Returns:
		np.ndarray: First index of the range of each rank, and npointG at the end (MPI_SIZE+1,).
	'''
	npointG = int(mpi_reduce(int(gids.max())+1 if gids.shape[0] > 0 else 0,op='max',all=True))
	return np.array([worksplit(0,npointG,irank,nWorkers=MPI_SIZE)[0] for irank in range(MPI_SIZE)]+[npointG],np.int64)

def _mpi_index_rank(gids,bounds):
	r'''Rank whose range holds each global index, for the ranges of _mpi_index_ranges.'''
	return np.searchsorted(bounds,gids,side='right') - 1


@nvtxp('mpi_multiplicity',color='red')
def mpi_multiplicity(gids):
	r'''
	Number of ranks that hold each entry, and whether this rank owns it, from the global index of each local entry.

	Entries with the same global index on several ranks, such as the points on the
	boundaries between partitions, are shared: the owner is the lowest rank that holds
	the entry. Each global index is sent to the rank responsible for a range of
	indices, which counts them and sends the counts back, so no rank holds an array
	of all the global indices. Collective: every rank must call it.

	Args:
		gids (np.ndarray): Global index of each local entry, each one at most once per rank (n,).

	Returns:
		tuple[np.ndarray, np.ndarray]: Number of ranks that hold each local entry (n,), and whether this rank owns it (n,).
	'''
	gids = np.asarray(gids,dtype=np.int64)
	if MPI_SIZE == 1: return np.ones(gids.shape,np.int64), np.ones(gids.shape,bool)
	# Send (index, rank) to the rank responsible for each index; the sorted indices are grouped by destination
	ug, inv = np.unique(gids,return_inverse=True)
	bounds  = _mpi_index_ranges(gids)
	istart, iend = int(bounds[MPI_RANK]), int(bounds[MPI_RANK+1])
	dest    = _mpi_index_rank(ug,bounds)
	recv = mpi_alltoallv(np.column_stack((ug,np.full(ug.shape,MPI_RANK,np.int64))),np.bincount(dest,minlength=MPI_SIZE))
	# Count the ranks of each index of the range and find the lowest one
	g, r  = recv[:,0] - istart, recv[:,1]
	count = np.bincount(g,minlength=iend-istart)
	owner = np.full((iend-istart,),MPI_SIZE,np.int64)
	np.minimum.at(owner,g,r)
	# Answer each rank, in the order it sent its indices (received grouped by source rank)
	back = mpi_alltoallv(np.column_stack((count[g],owner[g] == r)).astype(np.int64),np.bincount(r,minlength=MPI_SIZE))
	return back[inv,0], back[inv,1].astype(bool)


@nvtxp('mpi_unmask',color='red')
def mpi_unmask(values, gids, owned, nranks=None):
	r'''
	Rows of all the local entries from the rows of the entries owned by this rank: the inverse of selecting the owned entries.

	Each shared entry gets the row of the rank that owns it (see mpi_multiplicity).
	Collective: every rank must call it.

	Args:
		values (np.ndarray): Rows of the owned entries, in local order (nowned,...).
		gids (np.ndarray): Global index of each local entry (n,).
		owned (np.ndarray): Whether this rank owns each local entry (n,), as given by mpi_multiplicity.
		nranks (np.ndarray, optional): Number of ranks that hold each local entry (n,), as given by mpi_multiplicity; with it only the rows of the shared entries are sent (default: ``None``, all the owned rows are sent).

	Returns:
		np.ndarray: Rows of all the local entries (n,...).
	'''
	gids  = np.asarray(gids,dtype=np.int64)
	owned = np.asarray(owned,dtype=bool)
	out   = np.empty((gids.shape[0],)+values.shape[1:],dtype=values.dtype)
	out[owned] = values
	if MPI_SIZE == 1: return out
	values = np.ascontiguousarray(values).reshape(values.shape[0],int(np.prod(values.shape[1:],dtype=np.int64)))
	# Owners send their rows, and the others the indices they need, to the rank responsible for each index
	bounds   = _mpi_index_ranges(gids)
	istart, iend = int(bounds[MPI_RANK]), int(bounds[MPI_RANK+1])
	# Only shared entries are requested: their owners send them (all the owned ones without nranks)
	osel     = np.ones((int(owned.sum()),),bool) if nranks is None else (np.asarray(nranks) > 1)[owned]
	og, oidx = np.unique(gids[owned][osel],return_index=True)
	oidx     = np.flatnonzero(osel)[oidx]
	odest    = _mpi_index_rank(og,bounds)
	ng, ninv = np.unique(gids[~owned],return_inverse=True)
	ndest    = _mpi_index_rank(ng,bounds)
	rows  = mpi_alltoallv(values[oidx],np.bincount(odest,minlength=MPI_SIZE))
	rg    = mpi_alltoallv(og,np.bincount(odest,minlength=MPI_SIZE)) - istart
	table = np.zeros((iend-istart,values.shape[1]),dtype=values.dtype)
	table[rg] = rows
	# Requests: indices grouped by source rank; answer each one with the stored row
	nsend = np.bincount(ndest,minlength=MPI_SIZE)
	req   = mpi_alltoallv(ng,nsend) - istart
	rsrc  = mpi_alltoallv(np.full(ng.shape,MPI_RANK,np.int64),nsend)
	back  = mpi_alltoallv(table[req],np.bincount(rsrc,minlength=MPI_SIZE))
	out[~owned] = back[ninv].reshape((ninv.shape[0],)+out.shape[1:])
	return out


@nvtxp('mpi_reduce',color='red')
def mpi_reduce(sendbuff,root=0,op='sum',all=False):
	r'''
	Reduce a value or array over all the ranks.

	Args:
		sendbuff (object): Local value or array.
		root (int, optional): Rank that receives (default: ``0``).
		op (str or MPI.Op, optional): Operation: ``'sum'``, ``'max'``, ``'min'`` (element by element, NaN if any value is NaN), ``'nansum'``, ``'nanmax'``, ``'nanmin'`` (element by element, ignoring NaN), ``'argmax'``, ``'argmin'`` (on (value, rank) pairs) or an MPI operation (default: ``'sum'``).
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
