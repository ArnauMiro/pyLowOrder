#!/usr/bin/env python
#
# pyLOM, utils.
#
# Parallel routines
#
# Last rev: 14/02/2025
from __future__ import print_function, division

import mpi4py, numpy as np
mpi4py.rc.recv_mprobe = False
from mpi4py import MPI

import numpy as np

MPI_COMM = MPI.COMM_WORLD
MPI_RANK = MPI_COMM.Get_rank()
MPI_SIZE = MPI_COMM.Get_size()

mpi_send = MPI_COMM.send
mpi_recv = MPI_COMM.recv


def worksplit(istart,iend,whoAmI,nWorkers=MPI_SIZE):
	r'''
	Range of items of one worker when the items istart to iend-1 are split evenly.

	The first workers get one more item when the split is not exact; when there
	are more workers than items, each gets one item and the rest none.

	Args:
		istart (int): First item.
		iend (int): Last item (excluded).
		whoAmI (int): Worker.
		nWorkers (int, optional): Number of workers (default: the number of MPI ranks).

	Returns:
		tuple[int, int]: First and last (excluded) item of the worker.
	'''
	istart_l, iend_l = istart, iend
	irange = iend - istart
	if (nWorkers < irange):
		# We split normally among processes assuming no remainder
		rangePerProcess = int(np.floor(irange/nWorkers))
		istart_l = istart   + whoAmI*rangePerProcess
		iend_l   = istart_l + rangePerProcess
		# Handle the remainder
		remainder = irange - rangePerProcess*nWorkers
		if remainder > whoAmI:
			istart_l += whoAmI
			iend_l   += whoAmI+1
		else:
			istart_l += remainder
			iend_l   += remainder
	else:
		# Each process will forcefully conduct one instant.
		# One item per worker, counted from istart; the workers left over get none
		istart_l = istart + whoAmI   if istart + whoAmI < iend else iend
		iend_l   = istart + whoAmI+1 if istart + whoAmI < iend else iend

	return istart_l, iend_l


def writesplit(npoints,write_master):
	r'''
	Range of rows of this rank in a file written rank after rank.

	Each rank receives the end of the previous one and passes its own end to the
	next one.

	Args:
		npoints (int): Number of rows of this rank.
		write_master (bool): Rank 0 also writes; otherwise the chain starts at rank 1.

	Returns:
		tuple[int, int]: First and last (excluded) row of this rank.
	'''
	rstart = 1 if not write_master else 0
	istart, iend = 0, 0 
	# Select in which order the processors will write
	if MPI_RANK == rstart:
		# send to next where to start writing
		istart, iend = 0, npoints
		mpi_send(iend,dest=MPI_RANK+1)
	elif MPI_RANK == MPI_SIZE-1:
		# receive from the previous where to start writing
		istart = mpi_recv(source=MPI_RANK-1) 
		iend   = istart + npoints
	else:
		# receive from the previous where to start writing
		istart = mpi_recv(source=MPI_RANK-1) 
		iend   = istart + npoints
		# send to next where to start writing
		mpi_send(iend,dest=MPI_RANK+1) 
	return istart, iend

def split(array,root=0):
	r'''
	Split an array by rows, one block per rank, with worksplit.

	Args:
		array (np.ndarray): Array to split; only read on root.
		root (int, optional): Rank that splits (default: ``0``).

	Returns:
		list: Blocks of rows on root, None on the other ranks.
	'''
	return np.vsplit(array,[worksplit(0,array.shape[0],i)[1] for i in range(MPI_SIZE-1)]) if MPI_RANK==root else None

def is_rank_or_serial(root=0):
	r'''
	Whether this rank is the given one, or the run is serial.

	Args:
		root (int, optional): Rank to check (default: ``0``).

	Returns:
		bool: True on that rank or in a serial run.
	'''
	return MPI_RANK == root or MPI_SIZE == 1

def pprint(rank,*args,**kwargs):
	r'''
	Print from one rank, or from every rank with a negative rank.

	In parallel the output starts with the rank. Works as print otherwise.

	Args:
		rank (int): Rank that prints; negative for every rank.
		*args: Passed to print.
		**kwargs: Passed to print.
	'''
	if MPI_SIZE == 1:
		print(*args,**kwargs)
	elif rank < 0:
		print('Rank %d:'%MPI_RANK,*args,**kwargs)
	elif rank == MPI_RANK:
		print('Rank %d:'%rank,*args,**kwargs)
