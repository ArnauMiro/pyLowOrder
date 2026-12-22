#!/usr/bin/env python
#
# pyLOM, IO
#
# H5 Input Output
#
# Last rev: 31/07/2021
from __future__ import print_function, division

import os, numpy as np, h5py

from collections import OrderedDict

from ..partition_table import PartitionTable
from ..mesh            import MTYPE2ID, ID2MTYPE
from ..utils           import cr, MPI_COMM, MPI_RANK, MPI_SIZE, is_rank_or_serial, worksplit, mpi_reduce, mpi_alltoallv, raiseError, raiseWarning


PYLOM_H5_VERSION = (3,0)

H5_APPEND_MODE         = 'appendMode'
H5_APPEND_CURSOR       = 'appendCursor'
H5_APPEND_BLOCK_SIZE   = 'appendBlockSize'
H5_APPEND_NOPARTITION  = 'appendNoPartition'
H5_RESIZABLE_APPEND    = 'resizable'
H5_APPEND_CHUNK_BYTES  = 1024**2


def h5_resizable_append_cursor(file):
	r'''
	Committed length of a resizable append dataset.

	Args:
		file (h5py.Group): ``DATASET`` group of the file.

	Returns:
		int: Number of entries written, or None for a dataset that is not a resizable append.
	'''
	stored_append_type = file.attrs.get(H5_APPEND_MODE,None)
	if isinstance(stored_append_type,bytes): stored_append_type = stored_append_type.decode()
	if not stored_append_type == H5_RESIZABLE_APPEND: return None
	if not H5_APPEND_CURSOR in file.attrs:
		raiseError('Resizable append cursor is missing!')
	cursor = int(file.attrs[H5_APPEND_CURSOR])
	if cursor < 0: raiseError('Invalid resizable append cursor <%d>!'%cursor)
	return cursor


def h5_resizable_append_block_size(varDict,fieldDict):
	r'''
	Check a resizable append block and return its common length.

	Resizable append supports one appended dimension, so every variable has
	``idim=0`` and every field is a 2D array whose second dimension has the
	length of the variables.

	Args:
		varDict (dict): Variables of the block, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields of the block, ``{'name': {'ndim': int, 'value': np.ndarray}}``.

	Returns:
		int: Number of entries of the block.
	'''
	if varDict is None or len(varDict) == 0:
		raiseError('Resizable append requires at least one variable!')
	if fieldDict is None or len(fieldDict) == 0:
		raiseError('Resizable append requires at least one field!')
	block_sizes = []
	for var in sorted(varDict.keys()):
		value = np.asarray(varDict[var]['value'])
		if not int(varDict[var]['idim']) == 0:
			raiseError('Resizable append variable <%s> must have idim=0!'%var)
		if not value.ndim == 1:
			raiseError('Resizable append variable <%s> must be one-dimensional!'%var)
		block_sizes.append(value.shape[0])
	for var in sorted(fieldDict.keys()):
		value = np.asarray(fieldDict[var]['value'])
		if int(fieldDict[var]['ndim']) < 1:
			raiseError('Resizable append field <%s> has an invalid ndim!'%var)
		if not value.ndim == 2:
			raiseError('Resizable append field <%s> must have one append dimension!'%var)
		block_sizes.append(value.shape[1])
	if block_sizes[0] < 1:
		raiseError('Resizable append blocks cannot be empty!')
	if not all(size == block_sizes[0] for size in block_sizes):
		raiseError('All variables and fields in a resizable append must have the same size!')
	return block_sizes[0]


def h5_resizable_append_capacity(block_size,append_total_size):
	r'''
	Initial or requested physical capacity of a resizable append dataset.

	``append_total_size`` reserves space but is not a hard maximum: the HDF5
	arrays keep an unlimited append dimension.

	Args:
		block_size (int): Number of entries of one block.
		append_total_size (int): Requested total capacity, or None for one block.

	Returns:
		int: Capacity, at least one block.
	'''
	if append_total_size is None: return block_size
	if isinstance(append_total_size,(bool,np.bool_)) or not isinstance(append_total_size,(int,np.integer)):
		raiseError('append_total_size must be a positive integer!')
	if append_total_size < 1:
		raiseError('append_total_size must be a positive integer!')
	return max(block_size,int(append_total_size))


def h5_save_partition(file,ptable):
	r'''
	Write a partition table in an open HDF5 file.

	Args:
		file (h5py.Group): Open file or group.
		ptable (PartitionTable): Partition table to save.
	'''
	# Create a group for the mesh
	group = file.create_group('PARTITIONS')
	group.create_dataset('NSubD',(1,),dtype='i4',data=ptable.n_partitions)
	group.create_dataset('Ids',(ptable.n_partitions,),dtype='i4',data=ptable.Ids)
	group.create_dataset('Elements',(ptable.n_partitions,),dtype='i4',data=ptable.Elements)
	group.create_dataset('Points',(ptable.n_partitions,),dtype='i4',data=ptable.Points)
	# Rank 0 is a master without data (not one of the partitions)
	group.create_dataset('HasMaster',(1,),dtype='u1',data=ptable.has_master)

def h5_load_partition(file):
	r'''
	Read a partition table from an open HDF5 file.

	Args:
		file (h5py.Group): Open file or group.

	Returns:
		PartitionTable: The stored partition table.
	'''
	# Load file
	if not 'PARTITIONS' in file.keys(): raiseError('No partition table stored in dataset!')
	nparts   = int(file['PARTITIONS']['NSubD'][0])
	ids      = file['PARTITIONS']['Ids'][:]
	elements = file['PARTITIONS']['Elements'][:]
	points   = file['PARTITIONS']['Points'][:]
	# Files written before the master flag was stored have no master
	master   = bool(file['PARTITIONS']['HasMaster'][0]) if 'HasMaster' in file['PARTITIONS'] else False
	# Return partition class
	return PartitionTable(nparts,ids,elements,points,has_master=master)

def h5_save_partition_table(fname,ptable,*,mode='w'):
	r'''
	Save a partition table to an HDF5 file.

	Args:
		fname (str): Path of the file.
		ptable (PartitionTable): Partition table to save.
		mode (str, optional): Mode to open the file (default: ``'w'``).
	'''
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,mode)
	h5_save_partition(file,ptable)
	file.close()

def h5_load_partition_table(fname):
	r'''
	Load a partition table from an HDF5 file.

	Args:
		fname (str): Path of the file.

	Returns:
		PartitionTable: The stored partition table.
	'''
	file   = h5py.File(fname,'r',driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,'r')
	ptable = h5_load_partition(file)
	file.close()
	return ptable

def h5_save_meshes(file,mtype,xyz,conec,eltype,cellO,pointO,ptable):
	r'''
	Write a mesh in an open HDF5 group, each rank its own partition (repeated points kept).

	Args:
		file (h5py.Group): Open file or group.
		mtype (str): Mesh type, ``'STRUCT2D'``, ``'STRUCT3D'`` or ``'UNSTRUCT'``.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		conec (np.ndarray): Local connectivity (ncells,nnodcell).
		eltype (np.ndarray): Element type of each local cell (ncells,).
		cellO (np.ndarray): Global index of each local cell (ncells,).
		pointO (np.ndarray): Global index of each local point (npoints,).
		ptable (PartitionTable): Partition table of the mesh.
	'''
	# Save attributes
	file.attrs['NOPARTITION'] = False # Either nopartition=False or serial
	file.attrs['PARTS']       = ptable.n_partitions
	# Save the mesh type
	file.create_dataset('type',(1,),dtype='i4',data=MTYPE2ID[mtype])
	# Write the total number of cells and the total number of points
	# Assume we might be dealing with a parallel mesh
	ndim     = xyz.shape[1]
	nnodcell = conec.shape[1]
	npointG  = mpi_reduce(xyz.shape[0],op='sum',all=True) if ptable.n_partitions > 1 else xyz.shape[0]
	ncellG   = mpi_reduce(eltype.shape[0],op='sum',all=True) if ptable.n_partitions > 1 else eltype.shape[0]
	file.create_dataset('npoints',(1,),dtype='i4',data=npointG)
	file.create_dataset('ncells' ,(1,),dtype='i4',data=ncellG)
	# Create the rest of the datasets for parallel storage
	dxyz   = file.create_dataset('xyz',(npointG,ndim),dtype=xyz.dtype)
	dconec = file.create_dataset('connectivity',(ncellG,nnodcell),dtype='i4')
	deltyp = file.create_dataset('eltype',(ncellG,),dtype='u1')
	dcellO = file.create_dataset('cellOrder',(ncellG,),dtype='i4')
	dpoinO = file.create_dataset('pointOrder',(npointG,),dtype='i4')
	# Point dataset
	# Compute start and end of read, node data
	istartp, iend = ptable.partition_bounds(MPI_RANK,points=True)
	dxyz[istartp:iend,:]  = xyz
	dpoinO[istartp:iend]  = pointO
	# Compute start and end of read, cell data
	istart, iend = ptable.partition_bounds(MPI_RANK,points=False)
	dconec[istart:iend,:] = conec
	deltyp[istart:iend]   = eltype
	dcellO[istart:iend]   = cellO

def h5_save_meshes_nopartition(file,mtype,xyz,conec,eltype,cellO,pointO,ptable):
	r'''
	Write a mesh in an open HDF5 group without repeated points, so any number of ranks can read it.

	The connectivity is stored with global point indices.

	Args:
		file (h5py.Group): Open file or group.
		mtype (str): Mesh type, ``'STRUCT2D'``, ``'STRUCT3D'`` or ``'UNSTRUCT'``.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		conec (np.ndarray): Local connectivity (ncells,nnodcell).
		eltype (np.ndarray): Element type of each local cell (ncells,).
		cellO (np.ndarray): Global index of each local cell (ncells,).
		pointO (np.ndarray): Global index of each local point (npoints,).
		ptable (PartitionTable): Partition table of the mesh.
	'''
	# Save attributes
	file.attrs['NOPARTITION'] = True
	file.attrs['PARTS']       = ptable.n_partitions
	# Save the mesh type
	file.create_dataset('type',(1,),dtype='i4',data=MTYPE2ID[mtype])
	# Write the total number of cells and the total number of points
	# Assume we might be dealing with a parallel mesh
	ndim     = xyz.shape[1]
	nnodcell = conec.shape[1]
	npointG  = mpi_reduce(pointO.max() if pointO.shape[0] > 0 else 0,op='max',all=True) + 1
	ncellG   = mpi_reduce(cellO.max() if cellO.shape[0] > 0 else 0,op='max',all=True)  + 1
	file.create_dataset('npoints',(1,),dtype='i4',data=npointG)
	file.create_dataset('ncells' ,(1,),dtype='i4',data=ncellG)
	# Create the rest of the datasets for parallel storage
	dxyz   = file.create_dataset('xyz',(npointG,ndim),dtype=xyz.dtype)
	dconec = file.create_dataset('connectivity',(ncellG,nnodcell),dtype='i4')
	deltyp = file.create_dataset('eltype',(ncellG,),dtype='u1')
	dcellO = file.create_dataset('cellOrder',(ncellG,),dtype='i4')
	dpoinO = file.create_dataset('pointOrder',(npointG,),dtype='i4')
	# Send the points to the rank that writes them, then write one slice per rank
	plan   = h5_nopartition_plan(pointO,npointG,ptable)
	xyzw   = h5_nopartition_send(xyz,plan)
	orderw = np.zeros((plan['end']-plan['start'],),np.int32)
	orderw[plan['rows']] = plan['rows'] + plan['start']
	if plan['end'] > plan['start']:
		dxyz[plan['start']:plan['end'],:] = xyzw
		dpoinO[plan['start']:plan['end']] = orderw
	# Compute start and end of read, cell data
	istart, iend = ptable.partition_bounds(MPI_RANK,points=False)
	# Global point indices; -1 pads cells with fewer nodes
	dconec[istart:iend,:] = np.where(conec >= 0,pointO[conec],-1) if pointO.shape[0] > 0 else conec
	deltyp[istart:iend]   = eltype
	dcellO[istart:iend]   = cellO

def h5_load_meshes_size(file):
	r'''
	Number of points and cells of a mesh stored in an HDF5 group.

	Args:
		file (h5py.Group): Open file or group.

	Returns:
		tuple[int, int]: Number of points and number of cells.
	'''
	# If the mesh is present read the size
	npoints = int(file['npoints'][0])
	ncells  = int(file['ncells'][0])
	return npoints, ncells

def h5_load_meshes(file,ptable,repart):
	r'''
	Read the local part of a mesh from an HDF5 group.

	Args:
		file (h5py.Group): Open file or group.
		ptable (PartitionTable): Partition table to read the mesh with.
		repart (bool): Repartition the mesh: each rank reads its cells and the points they use.

	Returns:
		tuple: Mesh type, local coordinates, local connectivity, element types, global cell indices and global point indices.
	'''
	# Check how the mesh was stored
	nopartition = file.attrs.get('NOPARTITION',True)
	# A file with repeated points is read with its own partition table, master included
	if not nopartition and not ptable.check_split():
		raiseError(f'Loading a mesh saved in nopartition={nopartition} with different parts (orig: {ptable.n_partitions}{" plus a master" if ptable.has_master else ""}, actual: {MPI_SIZE})')
	# Read mesh type
	mtype  = ID2MTYPE[int(file['type'][0])]
	# Read cell related variables
	istart, iend = ptable.partition_bounds(MPI_RANK,points=False)
	conec  = file['connectivity'][istart:iend,:].astype(np.int32,copy=False)
	eltype = file['eltype'][istart:iend].astype(np.int32)
	# Build cell order from zero using the partition table
	# so that we generate a global array
	cellO  = np.arange(istart,iend,1,dtype=np.int32) 
	# Read point related variables
	if repart:
		# Warning! Repartition will only work if the input file is serial
		# i.e., it does not have any repeated nodes, otherwise it won't work
		ptable.create_partition_points(conec)
		inods  = h5_rows(ptable.partition_points())
		if not nopartition: raiseWarning(f'Repartition of mesh will only work if the input file is serial!')
	else:
		istart, iend = ptable.partition_bounds(MPI_RANK,points=True)
		inods = np.s_[istart:iend]
	xyz    = file['xyz'][inods,:]
	pointO = file['pointOrder'][inods].astype(np.int32,copy=False)
	# The connectivity holds rows of the file: number them from the first row read
	# (-1 pads cells with fewer nodes)
	if nopartition == True:
		mask = conec >= 0
		conec[mask] = conec[mask] - inods.start if isinstance(inods,slice) else np.searchsorted(inods,conec[mask])
	# Return
	return mtype, xyz, conec, eltype, cellO, pointO

def h5_save_points(file,xyz,order,ptable,point):
	r'''
	Write the points of a dataset in an HDF5 group, each rank its own partition.

	Args:
		file (h5py.Group): Open file or group.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		order (np.ndarray): Global index of each local point (npoints,).
		ptable (PartitionTable): Partition table of the data.
		point (bool): Whether the data is on points (True) or cells (False).
	'''
	# Save attributes
	file.attrs['NOPARTITION'] = False # Either nopartition=False or serial
	file.attrs['PARTS']       = ptable.n_partitions
	# Obtain number of points
	npointG = mpi_reduce(xyz.shape[0],op='sum',all=True) if ptable.n_partitions > 1 else xyz.shape[0]
	ndim    = xyz.shape[1]
	file.create_dataset('pointData',(1,),dtype='i4',data=point)
	file.create_dataset('npoints',(1,),dtype='i4',data=npointG)
	# Create the rest of the datasets for parallel storage
	dxyz   = file.create_dataset('xyz',(npointG,ndim),dtype=xyz.dtype)
	dpoinO = file.create_dataset('order',(npointG,),dtype='i4')
	# Skip empty part (the master holds no data)
	if order.shape[0] == 0: return
	# Compute start and end of read, node data
	istart, iend = ptable.partition_bounds(MPI_RANK,points=point)
	dxyz[istart:iend,:] = xyz
	dpoinO[istart:iend] = order

def h5_save_points_nopartition(file,xyz,order,ptable,point):
	r'''
	Write the points of a dataset in an HDF5 group without repeated points.

	Args:
		file (h5py.Group): Open file or group.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		order (np.ndarray): Global index of each local point (npoints,).
		ptable (PartitionTable): Partition table of the data.
		point (bool): Whether the data is on points (True) or cells (False).

	Returns:
		dict: Plan from h5_nopartition_plan, to write the fields with h5_fill_field_datasets.
	'''
	# Save attributes
	file.attrs['NOPARTITION'] = True
	file.attrs['PARTS']       = ptable.n_partitions
	# Assume we might be dealing with a parallel mesh
	npointG = mpi_reduce(order.max() if order.shape[0] > 0 else 0,op='max',all=True) + 1
	ndim    = xyz.shape[1]
	file.create_dataset('pointData',(1,),dtype='i4',data=point)
	file.create_dataset('npoints',(1,),dtype='i4',data=npointG)
	# Create the rest of the datasets for parallel storage
	dxyz   = file.create_dataset('xyz',(npointG,ndim),dtype=xyz.dtype)
	dpoinO = file.create_dataset('order',(npointG,),dtype='i4')
	# Send the points to the rank that writes them, then write one slice per rank
	plan   = h5_nopartition_plan(order,npointG,ptable)
	xyzw   = h5_nopartition_send(xyz,plan)
	orderw = np.zeros((plan['end']-plan['start'],),np.int32)
	orderw[plan['rows']] = plan['rows'] + plan['start']
	if plan['end'] > plan['start']:
		dxyz[plan['start']:plan['end'],:] = xyzw
		dpoinO[plan['start']:plan['end']] = orderw
	return plan

def h5_nopartition_plan(order,npointG,ptable):
	r'''
	Plan to send the points of every rank to the rank that writes them in a file without repeated points.

	Each rank writes the contiguous range of global points given by worksplit,
	so every write to the file is a single slice. A rank sends each of its points
	once; a point repeated on several ranks is received once from each of them,
	with the same values.

	Args:
		order (np.ndarray): Global index of each local point (npoints,).
		npointG (int): Global number of points.
		ptable (PartitionTable): Partition table of the data.

	Returns:
		dict: Local points to send (``src``), points sent to each rank (``counts``), rows of the range of this rank where the received points go (``rows``), the range of this rank (``start``, ``end``), and for :func:`h5_nopartition_write` the global index and destination rank of each point sent (``gids``, ``dest``) and the first global point of every rank (``bounds``).
	'''
	istart, iend = worksplit(0,npointG,MPI_RANK,nWorkers=MPI_SIZE)
	bounds = np.array([worksplit(0,npointG,irank,nWorkers=MPI_SIZE)[0] for irank in range(MPI_SIZE)] + [npointG],np.int64)
	# Sorted global indices are already grouped by destination rank
	gids,src = np.unique(order,return_index=True)
	gids     = gids.astype(np.int64)
	dest     = np.searchsorted(bounds,gids,side='right') - 1
	counts   = np.bincount(dest,minlength=MPI_SIZE)
	rows     = mpi_alltoallv(gids,counts) - istart
	return {'src':src,'counts':counts,'rows':rows,'start':istart,'end':iend,'gids':gids,'dest':dest,'bounds':bounds}

def h5_nopartition_send(value,plan):
	r'''
	Send the rows of the local points to the rank that writes them, following h5_nopartition_plan.

	Args:
		value (np.ndarray): One row per local point (npoints,...).
		plan (dict): Plan from h5_nopartition_plan.

	Returns:
		np.ndarray: Rows of the range of points of this rank (end-start,...); zero for a global index that no rank has.
	'''
	recv = mpi_alltoallv(value[plan['src']],plan['counts'])
	out  = np.zeros((plan['end']-plan['start'],)+value.shape[1:],dtype=value.dtype)
	out[plan['rows']] = recv
	return out

# Most bytes a rank sends in one round of h5_nopartition_write
H5_NOPARTITION_BLOCK_BYTES = 2**30

def h5_nopartition_write(dset,value,ndim,plan,cols=None):
	r'''
	Send the rows of the local points to the rank that writes them and write them, following
	h5_nopartition_plan, in rounds of rows so that no rank holds more than a block at a time.

	In round k every rank writes rows k*n to (k+1)*n of its range, and every rank sends the points
	that fall there. n is set so that a rank sends at most H5_NOPARTITION_BLOCK_BYTES in a round;
	every rank makes the same number of rounds. Without rounds a rank would hold, on top of its
	data, a copy of the points it sends, the points it receives and its whole range.

	Args:
		dset (h5py.Dataset): Dataset with ndim rows per global point.
		value (np.ndarray): ndim rows per local point (ndim*npoints,...).
		ndim (int): Rows per point.
		plan (dict): Plan from h5_nopartition_plan.
		cols (slice, optional): Columns of dset to write; None for all (default: ``None``).
	'''
	value    = np.asarray(value)
	v        = value.reshape((-1,ndim)+value.shape[1:])     # one row per point holding its ndim components
	rowbytes = max(1,int(np.prod(v.shape[1:],dtype=np.int64))*v.itemsize)
	nrows    = max(1,H5_NOPARTITION_BLOCK_BYTES//(MPI_SIZE*rowbytes))
	nmax     = int(np.max(np.diff(plan['bounds'])))         # largest range, the same on every rank
	offs     = plan['gids'] - plan['bounds'][plan['dest']]  # row of each point sent in the range of its rank
	for r0 in range(0,max(nmax,1),nrows):
		mask   = (offs >= r0) & (offs < r0 + nrows)
		counts = np.bincount(plan['dest'][mask],minlength=MPI_SIZE)
		rows   = mpi_alltoallv(offs[mask],counts) - r0
		recv   = mpi_alltoallv(v[plan['src'][mask]],counts)
		w0, w1 = plan['start'] + r0, min(plan['start'] + r0 + nrows,plan['end'])
		if w1 > w0:
			out = np.zeros((w1-w0,)+v.shape[1:],dtype=v.dtype)  # zero for a global index that no rank has
			out[rows] = recv
			out = out.reshape((-1,)+value.shape[1:])
			if cols is None: dset[ndim*w0:ndim*w1] = out
			else:            dset[ndim*w0:ndim*w1,cols] = out

def h5_load_dset_size(file):
	r'''
	Number of points of a dataset stored in an HDF5 group and whether they are points or cells.

	Args:
		file (h5py.Group): Open file or group.

	Returns:
		tuple[int, int]: Number of points and the point flag (1 points, 0 cells).
	'''
	# Crash if mesh is not present
	if not 'xyz' in file.keys():
		raiseError('Repartition is not possible without the points!')
	# If the mesh is present read the size
	npoints = int(file['npoints'][0])
	point   = int(file['pointData'][0])
	return npoints, point

# Most bytes a rank reads or writes in one HDF5 call. MPI-IO counts bytes in an int, so through
# the mpio driver a single call of 2 GiB or more fails ("can't convert from size to size_i")
H5_IO_BLOCK_BYTES = 2**30

def h5_read_rows(dset,rows,cols=()):
	r'''
	Read rows of an HDF5 dataset in blocks of at most H5_IO_BLOCK_BYTES, so that no single call
	exceeds the size MPI-IO can handle. Gives the same array as ``dset[(rows,)+cols]``.

	Args:
		dset (h5py.Dataset): Dataset to read.
		rows (slice or np.ndarray): Rows to read, a slice with unit step or increasing indices (as from h5_rows).
		cols (tuple, optional): Selections of the other axes, as slices with unit step (default: all).

	Returns:
		np.ndarray: The rows read.
	'''
	cols  = tuple(cols) + tuple(np.s_[:] for _ in range(len(dset.shape) - 1 - len(cols)))
	rest  = tuple(len(range(*c.indices(n))) for c, n in zip(cols,dset.shape[1:]))
	if isinstance(rows,slice):
		r0, r1, _ = rows.indices(dset.shape[0])
		nrows     = max(r1 - r0,0)
		sub       = lambda i0, i1: np.s_[r0+i0:r0+i1]
	else:
		nrows = rows.shape[0]
		sub   = lambda i0, i1: rows[i0:i1]
	out   = np.empty((nrows,)+rest,dtype=dset.dtype)
	nblk  = max(1,H5_IO_BLOCK_BYTES//max(1,int(np.prod(rest,dtype=np.int64))*out.itemsize))
	for i0 in range(0,nrows,nblk):
		i1 = min(i0 + nblk,nrows)
		out[i0:i1] = dset[(sub(i0,i1),)+cols]
	return out

def h5_write_rows(dset,istart,value,cols=()):
	r'''
	Write ``value`` in the rows of an HDF5 dataset that start at ``istart``, in blocks of at most
	H5_IO_BLOCK_BYTES, so that no single call exceeds the size MPI-IO can handle. Does the same as
	``dset[(np.s_[istart:istart+len(value)],)+cols] = value``.

	Args:
		dset (h5py.Dataset): Dataset to write.
		istart (int): First row to write.
		value (np.ndarray): Rows to write.
		cols (tuple, optional): Selections of the other axes, as slices (default: all).
	'''
	value = np.asarray(value)
	nrows = value.shape[0]
	nblk  = max(1,H5_IO_BLOCK_BYTES//max(1,int(np.prod(value.shape[1:],dtype=np.int64))*max(1,value.itemsize)))
	for i0 in range(0,nrows,nblk):
		i1 = min(i0 + nblk,nrows)
		dset[(np.s_[istart+i0:istart+i1],)+tuple(cols)] = value[i0:i1]

def h5_rows(rows):
	r'''
	Rows to read from an HDF5 dataset: a slice when they are a contiguous increasing range, which h5py reads much faster than an index array.

	Args:
		rows (np.ndarray): Rows to read, increasing.

	Returns:
		slice or np.ndarray: A slice for a contiguous range, otherwise rows.
	'''
	if rows.shape[0] == 0: return np.s_[0:0]
	if rows[-1] - rows[0] + 1 == rows.shape[0] and np.all(np.diff(rows) == 1): return np.s_[int(rows[0]):int(rows[-1])+1]
	return rows

def h5_load_points(file,ptable,point):
	r'''
	Read the local points of a dataset from an HDF5 group.

	Args:
		file (h5py.Group): Open file or group.
		ptable (PartitionTable): Partition table to read the points with; its nodes are set if they were not.
		point (bool): Whether the data is on points (True) or cells (False).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local coordinates and global index of each local point.
	'''
	nopartition = file.attrs.get('NOPARTITION',True)
	parts       = file.attrs.get('PARTS',1)
	if ptable.nodes is None or not point:
		# Warning! Repartition will only work if the input file is serial
		# i.e., it does not have any repeated nodes, otherwise it won't work
		istart, iend = ptable.partition_bounds(MPI_RANK,points=point)
		ptable.nodes = np.arange(istart,iend,dtype=np.int32)
		if not nopartition and parts != ptable.n_partitions: raiseWarning(f'Repartition of dataset will only work if the input file is serial!')
	inods = h5_rows(ptable.nodes)
	xyz   = file['xyz'][inods,:]
	order = file['order'][inods]
	# Return
	return xyz, order

def h5_create_variable_datasets(file,varDict,ipart=-1):
	r'''
	Create the datasets of the variables in an HDF5 group.

	Args:
		file (h5py.Group): Open file or group.
		varDict (dict): Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		ipart (int, optional): Part of an appended dataset; -1 for a dataset in one part (default: ``-1``).

	Returns:
		dict: The created h5py datasets of each variable.
	'''
	# Create group for variables
	group = file.create_group('VARIABLES_%d'%ipart if ipart >= 0 else 'VARIABLES')
	dsetDict = {}
	for var in varDict.keys():
		vargroup = group.create_group(var)
		nvars    = varDict[var]['value'].shape[0]
		dsetDict[var] = {
			'idim'  : vargroup.create_dataset('idim' ,(1,),dtype='i4'),
			'value' : vargroup.create_dataset('value',(nvars,),dtype=varDict[var]['value'].dtype),
		}
	return dsetDict

def h5_fill_variable_datasets(dsetDict,varDict):
	r'''
	Write the variables in the datasets created by h5_create_variable_datasets.

	Args:
		dsetDict (dict): Datasets of each variable.
		varDict (dict): Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.
	'''
	# The variables are the same on every rank, one rank writes them
	if not is_rank_or_serial(0): return
	for var in dsetDict.keys():
		# Fill dataset
		dsetDict[var]['idim'][:]  = varDict[var]['idim']
		dsetDict[var]['value'][:] = varDict[var]['value']

def h5_load_variables_single(file):
	r'''
	Read the variables of a dataset stored in one part.

	Args:
		file (h5py.Group): Open file or group.

	Returns:
		dict: Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.
	'''
	cursor  = h5_resizable_append_cursor(file)
	varDict = {}
	for v in file['VARIABLES'].keys():
		vargroup = file['VARIABLES'][v]
		varDict[v] = {
			'idim'  : int(vargroup['idim'][0]),
			'value' : vargroup['value'][:cursor] if not cursor is None else vargroup['value'][()],
		}
	# Return
	return varDict

def h5_load_variables_multi(file,npart):
	r'''
	Read the variables of a dataset stored in several appended parts, joined in order.

	Args:
		file (h5py.Group): Open file or group.
		npart (int): Number of parts.

	Returns:
		dict: Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.
	'''
	# Scan for variables in first partition and build variable dictionary
	varDict = {}
	for v in file['VARIABLES_0'].keys():
		# Join the values of every part once
		varDict[v] = {
			'idim'  : int(file['VARIABLES_0'][v]['idim'][0]),
			'value' : np.concatenate([file['VARIABLES_%d'%ipart][v]['value'][()] for ipart in range(npart)]),
		}
	# Return
	return varDict

def h5_create_field_datasets(file,fieldDict,ipart=-1):
	r'''
	Create the datasets of the fields in an HDF5 group.

	Args:
		file (h5py.Group): Open file or group.
		fieldDict (dict): Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ipart (int, optional): Part of an appended dataset; -1 for a dataset in one part (default: ``-1``).

	Returns:
		dict: The created h5py datasets of each field.
	'''
	# Create group for variables
	group = file.create_group('FIELDS_%d'%ipart if ipart >= 0 else 'FIELDS')
	dsetDict = {}
	# Every point stores ndim rows. ndim comes from the field: the rows summed over the
	# partitions would count twice the points that several partitions share
	npoin = int(file['xyz'].shape[0])
	for var in fieldDict.keys():
		vargroup = group.create_group(var)
		ndim  = fieldDict[var]['ndim']
		dims  = tuple([ndim*npoin] + [fieldDict[var]['value'].shape[ivar+1] for ivar in range(len(fieldDict[var]['value'].shape) - 1)])
		dsetDict[var] = {
			'ndim'  : vargroup.create_dataset('ndim' ,(1,),dtype='i4'),
			'nvar'  : vargroup.create_dataset('nvar' ,(1,),dtype='i4'),
			'vars'  : vargroup.create_dataset('vars' ,(len(fieldDict[var]['value'].shape) - 1,),dtype='i4'),
			'value' : vargroup.create_dataset('value',dims,dtype=fieldDict[var]['value'].dtype),
		}
	return dsetDict

def h5_fill_field_datasets(dsetDict,fieldDict,ptable,point,plan=None):
	r'''
	Write the local rows of the fields in the datasets created by h5_create_field_datasets.

	Args:
		dsetDict (dict): Datasets of each field.
		fieldDict (dict): Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ptable (PartitionTable): Partition table of the data.
		point (bool): Whether the data is on points (True) or cells (False).
		plan (dict, optional): Plan from h5_nopartition_plan to write a file without repeated points; None to write the contiguous rows of the partition (default: ``None``).
	'''
	for var in dsetDict.keys():
		ndim  = fieldDict[var]['ndim']
		value = np.asarray(fieldDict[var]['value'])
		# The sizes are the same on every rank, one rank writes them
		if is_rank_or_serial(0):
			dsetDict[var]['ndim'][:]  = ndim
			dsetDict[var]['nvar'][:]  = len(value.shape) - 1
			dsetDict[var]['vars'][:]  = value.shape[1:]
		if plan is None:
			# Compute start and end bounds for the variable
			istart, iend = ptable.partition_bounds(MPI_RANK,ndim=ndim,points=point)
<<<<<<< HEAD
			h5_write_rows(dsetDict[var]['value'],istart,value)
=======
			dsetDict[var]['value'][istart:iend] = value # any number of axes, also a field without variables
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
		else:
			# Every rank sends its points and writes its range, in rounds;
			# point p stores its ndim components in rows ndim*p, ..., ndim*p + ndim-1
			h5_nopartition_write(dsetDict[var]['value'],value,ndim,plan)


def h5_create_resizable_variable_datasets(file,varDict,capacity,block_size):
	r'''
	Create the ``VARIABLES`` group with resizable value arrays.

	Args:
		file (h5py.Group): ``DATASET`` group of the file.
		varDict (dict): Variables of the first block, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		capacity (int): Initial physical length of each value array.
		block_size (int): Number of entries of every block.
	'''
	group = file.create_group('VARIABLES')
	for var in sorted(varDict.keys()):
		vargroup  = group.create_group(var)
		value     = np.asarray(varDict[var]['value'])
		itemsize  = max(1,value.dtype.itemsize)
		chunk_len = min(block_size,max(1,H5_APPEND_CHUNK_BYTES//itemsize))
		vargroup.create_dataset('idim',(1,),dtype='i4',data=int(varDict[var]['idim']))
		vargroup.create_dataset('value',(capacity,),maxshape=(None,),chunks=(chunk_len,),dtype=value.dtype)


def h5_create_resizable_field_datasets(file,fieldDict,capacity,block_size):
	r'''
	Create the ``FIELDS`` group with resizable value arrays.

	Only the last (appended) dimension is unlimited. The spatial dimension is
	fixed by the first block, and ``vars`` keeps the number of entries written,
	not the reserved capacity.

	Args:
		file (h5py.Group): ``DATASET`` group of the file.
		fieldDict (dict): Fields of the first block, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		capacity (int): Initial physical length of each value array.
		block_size (int): Number of entries of every block.
	'''
	group   = file.create_group('FIELDS')
	npoints = int(file['npoints'][0])
	for var in sorted(fieldDict.keys()):
		vargroup  = group.create_group(var)
		value     = np.asarray(fieldDict[var]['value'])
		ndim      = int(fieldDict[var]['ndim'])
		nrows     = ndim*npoints
		itemsize  = max(1,value.dtype.itemsize)
		timechunk = min(block_size,max(1,H5_APPEND_CHUNK_BYTES//itemsize))
		rowchunk  = min(nrows,max(1,H5_APPEND_CHUNK_BYTES//(itemsize*timechunk)))
		vargroup.create_dataset('ndim',(1,),dtype='i4',data=ndim)
		vargroup.create_dataset('nvar',(1,),dtype='i4',data=1)
		vargroup.create_dataset('vars',(1,),dtype='i4',data=0)
		vargroup.create_dataset('value',(nrows,capacity),maxshape=(nrows,None),chunks=(rowchunk,timechunk),dtype=value.dtype)


def h5_validate_resizable_append_input(xyz,varDict,fieldDict,ordering,point,ptable,nopartition):
	r'''
	Check the local input of a resizable append (cheap shape checks only).

	Args:
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables of the block, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields of the block, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
		nopartition (bool): Whether the rows are stored by their global index.

	Returns:
		int: Number of entries of the block.
	'''
	if ptable is None:
		raiseError('Resizable append requires a partition table!')
	xyz      = np.asarray(xyz)
	ordering = np.asarray(ordering)
	if not xyz.ndim == 2:
		raiseError('Resizable append coordinates must be a two-dimensional array!')
	if not ordering.ndim == 1 or not ordering.shape[0] == xyz.shape[0]:
		raiseError('Resizable append ordering must contain one entry per point!')
	if not np.issubdtype(ordering.dtype,np.integer):
		raiseError('Resizable append ordering must contain integers!')
	block_size = h5_resizable_append_block_size(varDict,fieldDict)
	for var in sorted(fieldDict.keys()):
		ndim = int(fieldDict[var]['ndim'])
		if not np.asarray(fieldDict[var]['value']).shape[0] == ndim*ordering.shape[0]:
			raiseError('Resizable append field <%s> has an invalid spatial size!'%var)
		if not nopartition:
			istart,iend = ptable.partition_bounds(MPI_RANK,ndim=ndim,points=point)
			if not iend-istart == np.asarray(fieldDict[var]['value']).shape[0]:
				raiseError('Resizable append field <%s> does not match its partition bounds!'%var)
	return block_size


def h5_validate_resizable_append_group(file,xyz,varDict,fieldDict,point,nopartition,block_size):
	r'''
	Check an existing resizable append group and return its cursor and capacity.

	Only the metadata of the file is checked (names, dtypes, dimensions and block
	size); keeping the mesh and partition of the first block is up to the caller.

	Args:
		file (h5py.Group): ``DATASET`` group of the file.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables of the block, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields of the block, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		point (bool): Whether the data is on points (True) or cells (False).
		nopartition (bool): Whether the rows are stored by their global index.
		block_size (int): Number of entries of the block.

	Returns:
		tuple[int, int]: Number of entries written and current physical capacity.
	'''
	cursor = h5_resizable_append_cursor(file)
	if cursor is None:
		raiseError('Existing DATASET was not created with append_resizable=True!')
	for attr in [H5_APPEND_BLOCK_SIZE,H5_APPEND_NOPARTITION]:
		if not attr in file.attrs: raiseError('Resizable append attribute <%s> is missing!'%attr)
	if not int(file.attrs[H5_APPEND_BLOCK_SIZE]) == block_size:
		raiseError('Resizable append block size differs from the first block!')
	if not bool(file.attrs[H5_APPEND_NOPARTITION]) == bool(nopartition):
		raiseError('Cannot change nopartition while appending to a resizable dataset!')
	if not bool(int(file['pointData'][0])) == bool(point):
		raiseError('Cannot change point data type while appending to a resizable dataset!')
	if not file['xyz'].shape[1] == xyz.shape[1]:
		raiseError('Resizable append coordinate dimension differs from the first block!')
	if not 'VARIABLES' in file or not 'FIELDS' in file:
		raiseError('Resizable append VARIABLES or FIELDS group is missing!')
	if not sorted(file['VARIABLES'].keys()) == sorted(varDict.keys()):
		raiseError('Resizable append variable names differ from the first block!')
	if not sorted(file['FIELDS'].keys()) == sorted(fieldDict.keys()):
		raiseError('Resizable append field names differ from the first block!')
	capacities = []
	for var in sorted(varDict.keys()):
		vargroup = file['VARIABLES'][var]
		value    = np.asarray(varDict[var]['value'])
		if not int(vargroup['idim'][0]) == int(varDict[var]['idim']):
			raiseError('Resizable append variable <%s> changed idim!'%var)
		if not vargroup['value'].dtype == value.dtype:
			raiseError('Resizable append variable <%s> changed dtype!'%var)
		if not vargroup['value'].ndim == 1 or not vargroup['value'].maxshape == (None,) or vargroup['value'].chunks is None:
			raiseError('Resizable append variable <%s> is not resizable!'%var)
		capacities.append(vargroup['value'].shape[0])
	for var in sorted(fieldDict.keys()):
		fieldgroup = file['FIELDS'][var]
		value      = np.asarray(fieldDict[var]['value'])
		ndim       = int(fieldDict[var]['ndim'])
		nrows      = ndim*int(file['npoints'][0])
		if not int(fieldgroup['ndim'][0]) == ndim or not int(fieldgroup['nvar'][0]) == 1:
			raiseError('Resizable append field <%s> changed dimensions!'%var)
		if not fieldgroup['vars'].shape == (1,) or not fieldgroup['value'].dtype == value.dtype:
			raiseError('Resizable append field <%s> has an incompatible schema!'%var)
		if not fieldgroup['value'].shape[0] == nrows or not fieldgroup['value'].maxshape == (nrows,None) or fieldgroup['value'].chunks is None:
			raiseError('Resizable append field <%s> is not resizable!'%var)
		capacities.append(fieldgroup['value'].shape[1])
	if len(set(capacities)) != 1:
		raiseError('Resizable append arrays have inconsistent capacities!')
	if cursor > capacities[0]:
		raiseError('Resizable append cursor exceeds the physical capacity!')
	return cursor,capacities[0]


def h5_resize_resizable_append_datasets(file,varDict,fieldDict,capacity):
	r'''
	Resize every append value array to the same physical capacity.

	Every MPI rank must call it, as extending an HDF5 dataset is a collective
	metadata operation.

	Args:
		file (h5py.Group): ``DATASET`` group of the file.
		varDict (dict): Variables of the block, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields of the block, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		capacity (int): New physical capacity.
	'''
	for var in sorted(varDict.keys()):
		file['VARIABLES'][var]['value'].resize((capacity,))
	for var in sorted(fieldDict.keys()):
		value = file['FIELDS'][var]['value']
		value.resize((value.shape[0],capacity))


def h5_fill_resizable_append_datasets(file,varDict,fieldDict,ordering,point,ptable,nopartition,cursor,end):
	r'''
	Write one block into resizable arrays that already have the needed size.

	The variables are replicated and rank 0 writes them. The rows of the fields
	are written by their owner rank, or, with ``nopartition``, first sent to the
	rank that writes their range of global points (see :func:`h5_nopartition_plan`),
	so that every rank writes one slice.

	Args:
		file (h5py.Group): ``DATASET`` group of the file.
		varDict (dict): Variables of the block, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields of the block, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
		nopartition (bool): Whether the rows are stored by their global index.
		cursor (int): First entry to write.
		end (int): Entry right after the block.
	'''
	if MPI_RANK == 0:
		for var in sorted(varDict.keys()):
			file['VARIABLES'][var]['value'][cursor:end] = np.asarray(varDict[var]['value'])
	if nopartition:
		# Every rank sends its points and writes its range
		plan = h5_nopartition_plan(np.asarray(ordering),int(file['npoints'][0]),ptable)
		for var in sorted(fieldDict.keys()):
			ndim  = int(fieldDict[var]['ndim'])
			value = np.asarray(fieldDict[var]['value']).reshape(-1,end-cursor)
			h5_nopartition_write(file['FIELDS'][var]['value'],value,ndim,plan,cols=slice(cursor,end))
		return
	for var in sorted(fieldDict.keys()):
		value = np.asarray(fieldDict[var]['value'])
		ndim  = int(fieldDict[var]['ndim'])
		dset  = file['FIELDS'][var]['value']
		istart,iend = ptable.partition_bounds(MPI_RANK,ndim=ndim,points=point)
		if not iend-istart == value.shape[0]:
			raiseError('Resizable append field <%s> does not match its partition bounds!'%var)
		dset[istart:iend,cursor:end] = value

def h5_load_fields_single(file,npoints,ptable,point):
	r'''
	Read the local rows of the fields of a dataset stored in one part.

	Args:
		file (h5py.Group): Open file or group.
		npoints (int): Number of local points.
		ptable (PartitionTable): Partition table to read the data with.
		point (bool): Whether the data is on points (True) or cells (False).

	Returns:
		dict: Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
	'''
	# Read variables
	cursor    = h5_resizable_append_cursor(file)
	fieldDict = {}
	for v in file['FIELDS'].keys():
		fieldgroup = file['FIELDS'][v]
		# Load point and dimensions
		ndim = int(fieldgroup['ndim'][0])
		dims = [ndim*npoints] + ([cursor] if not cursor is None else list(fieldgroup['vars']))
		# Select which points to load
		if point:
			inods = h5_rows(ptable.partition_points(ndim=ndim))
		else:
			# Use the partition bounds to recover the array
			istart, iend = ptable.partition_bounds(MPI_RANK,ndim=ndim,points=False)
			inods = np.s_[istart:iend]
		# Read only the committed part of a preallocated append dataset
		value  = h5_read_rows(fieldgroup['value'],inods,tuple(np.s_[:dim] for dim in dims[1:]))
		# Generate dictionary
		fieldDict[v] = {'ndim':ndim,'value':value}
	# Return
	return fieldDict

def h5_load_fields_multi(file,npoints,ptable,point,npart):
	r'''
	Read the local rows of the fields of a dataset stored in several appended parts.

	Each part may have its own size; the parts are placed one after the other
	along the axes of the variables.

	Args:
		file (h5py.Group): Open file or group.
		npoints (int): Number of local points.
		ptable (PartitionTable): Partition table to read the data with.
		point (bool): Whether the data is on points (True) or cells (False).
		npart (int): Number of parts.

	Returns:
		dict: Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
	'''
	# Scan for variables in first partition and build variable dictionary
	fieldDict = {}
	for v in file['FIELDS_0'].keys():
		fieldgroup = file['FIELDS_0'][v]
		# Load point and dimensions
		ndim = int(fieldgroup['ndim'][0])
		dims = [ndim*npoints] + list(np.sum([file['FIELDS_%d'%ipart][v]['vars'] for ipart in range(npart)],axis=0))
		# Now allocate output array
		value = np.zeros(dims,fieldgroup['value'].dtype)	
		# Generate dictionary
		fieldDict[v] = {'ndim':ndim,'value':value}
	# Read variables per partition. The partitions may differ in size, so each
	# one starts where the previous one ended and spans the sizes it stored
	pstart = np.zeros((len(fieldDict[v]['value'].shape)-1,),np.int64)
	for ipart in range(npart):
		pname = 'FIELDS_%d'%ipart
		psize = np.array(file[pname][v]['vars'],np.int64)
		pend  = pstart + psize
		# Read the partition
		for v in file[pname].keys():
			fieldgroup = file[pname][v]
			# Load ndim
			ndim   = int(fieldgroup['ndim'][0])
			sliced = tuple([np.s_[:]] + [np.s_[i:j] for (i,j) in zip(pstart,pend)])
			# Select which points to load
			if point:
				inods = h5_rows(ptable.partition_points(ndim=ndim))
			else:
				# Use the partition bounds to recover the array
				istart, iend = ptable.partition_bounds(MPI_RANK,ndim=ndim,points=False)
				inods = np.s_[istart:iend]
			# Read the values
			fieldDict[v]['value'][sliced] = h5_read_rows(fieldgroup['value'],inods)
		pstart = pend
	# Return
	return fieldDict


@cr('h5IO.save_dset')
def h5_save_dset(fname,xyz,varDict,fieldDict,ordering,point,ptable,mode='w',mpio=True,nopartition=False):
	r'''
	Save a dataset to an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the file.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
		mode (str, optional): Mode to open the file (default: ``'w'``).
		mpio (bool, optional): Use parallel IO when running on several ranks (default: ``True``).
		nopartition (bool, optional): Save without repeated points, so any number of ranks can read the file; parallel IO only (default: ``False``).
	'''
	if mpio and not MPI_SIZE == 1:
		h5_save_dset_mpio(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable,nopartition)
	else:
		h5_save_dset_serial(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable)

def h5_save_dset_serial(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable):
	r'''
	Save a dataset to an HDF5 file in serial; the file can be read on any number of ranks.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
	'''
	# Open file for writing
	file = h5py.File(fname,mode)
	file.attrs['Version'] = PYLOM_H5_VERSION
	# Create dataset group
	group = file.create_group('DATASET')
	# Save points
	h5_save_points(group,xyz,ordering,ptable,point)
	# Store the variables
	h5_fill_variable_datasets(h5_create_variable_datasets(group,varDict),varDict)
	# Store the fields
	h5_fill_field_datasets(h5_create_field_datasets(group,fieldDict),fieldDict,ptable,point)
	# A serial file has no repeated points, so any number of ranks can read it
	group.attrs['NOPARTITION'] = True
	file.close()

def h5_save_dset_mpio(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable,nopartition):
	r'''
	Save a dataset to an HDF5 file in parallel.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
		nopartition (bool): Save without repeated points, so any number of ranks can read the file.
	'''
	# Open file
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM)
	file.attrs['Version'] = PYLOM_H5_VERSION
	# Create dataset group
	group = file.create_group('DATASET')
	# Save points
	plan = h5_save_points_nopartition(group,xyz,ordering,ptable,point) if nopartition else None
	if not nopartition: h5_save_points(group,xyz,ordering,ptable,point)
	# Store the variables
	h5_fill_variable_datasets(h5_create_variable_datasets(group,varDict),varDict)
	# Store the fields
	h5_fill_field_datasets(h5_create_field_datasets(group,fieldDict),fieldDict,ptable,point,plan)
	file.close()


@cr('h5IO.append_dset')
def h5_append_dset(fname,xyz,varDict,fieldDict,ordering,point,ptable,mode='a',mpio=True,nopartition=False):
	r'''
	Append the variables and fields of a dataset as a new part of an HDF5 file.

	The file is created if it has no dataset yet. The part number is read from
	the file, so several files can be appended in the same run and a file written
	by an earlier run can be continued.

	Args:
		fname (str): Path of the file.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
		mode (str, optional): Mode to open the file (default: ``'a'``).
		mpio (bool, optional): Use parallel IO when running on several ranks (default: ``True``).
		nopartition (bool, optional): Save without repeated points, so any number of ranks can read the file; parallel IO only (default: ``False``).
	'''
	if mpio and not MPI_SIZE == 1:
		h5_append_dset_mpio(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable,nopartition)
	else:
		h5_append_dset_serial(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable)

def _h5_append_dset(file,xyz,varDict,fieldDict,ordering,point,ptable,nopartition):
	'''
	Append a part to the dataset of an open file. Everything is read from the file,
	so several files can be appended in the same run, and a file written by an
	earlier run can be continued
	'''
	plan = None
	if not 'DATASET' in file.keys():
		# The file has no dataset yet, we create it with the whole structure
		file.attrs['Version'] = PYLOM_H5_VERSION
		group = file.create_group('DATASET')
		plan  = h5_save_points_nopartition(group,xyz,ordering,ptable,point) if nopartition else None
		if not nopartition: h5_save_points(group,xyz,ordering,ptable,point)
	# Check the file version
	version = tuple(file.attrs['Version'])
	if not version == PYLOM_H5_VERSION:
		raiseError('File version <%s> not matching the tool version <%s>!'%(str(file.attrs['Version']),str(PYLOM_H5_VERSION)))
	group = file['DATASET']
	# The new part follows the ones already in the file
	ipart = int(np.sum([key.startswith('VARIABLES_') for key in group.keys()]))
	# Without repeated points the fields go through the rank that writes their range
	if nopartition and plan is None: plan = h5_nopartition_plan(ordering,int(group['npoints'][0]),ptable)
	# Store the variables
	h5_fill_variable_datasets(h5_create_variable_datasets(group,varDict,ipart=ipart),varDict)
	# Store the fields
	h5_fill_field_datasets(h5_create_field_datasets(group,fieldDict,ipart=ipart),fieldDict,ptable,point,plan)

def h5_append_dset_serial(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable):
	r'''
	Append a part to a dataset in an HDF5 file, in serial.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
	'''
	file = h5py.File(fname,mode)
	_h5_append_dset(file,xyz,varDict,fieldDict,ordering,point,ptable,False)
	# A serial file has no repeated points, so any number of ranks can read it
	file['DATASET'].attrs['NOPARTITION'] = True
	file.close()

def h5_append_dset_mpio(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable,nopartition):
	r'''
	Append a part to a dataset in an HDF5 file, in parallel.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
		nopartition (bool): Save without repeated points.
	'''
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM)
	_h5_append_dset(file,xyz,varDict,fieldDict,ordering,point,ptable,nopartition)
	file.close()


@cr('h5IO.append_dset_resizable')
def h5_append_dset_resizable(fname,xyz,varDict,fieldDict,ordering,point,ptable,append_total_size=None,mode='a',mpio=True,nopartition=False):
	r'''
	Append a block of fixed size to resizable HDF5 arrays.

	The file keeps the ``VARIABLES`` and ``FIELDS`` layout of a regular save. A
	cursor stored in the file separates the number of entries written from the
	reserved capacity, so reopening the file continues after the last committed
	block.

	Args:
		fname (str): Path of the file.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables of the block, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields of the block, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
		append_total_size (int, optional): Initial, or enlarged, physical capacity; the append dimension stays unlimited (default: ``None``, one block).
		mode (str, optional): Mode to open the file (default: ``'a'``).
		mpio (bool, optional): Use parallel IO; required when running on several ranks (default: ``True``).
		nopartition (bool, optional): Store the rows by their global index, so any number of ranks can read the file (default: ``False``).

	Note:
		Every block must have the length, names, dtypes and dimensions of the
		first. With ``nopartition``, points repeated on several ranks must have the
		same coordinates and field values on all of them. Every rank must pass the
		same names, dtypes, block size and ``append_total_size``, and every block
		the mesh and partition of the first; this is not checked. Files with
		reserved capacity need a pyLOM version that reads the append cursor.
	'''
	if not mpio and MPI_SIZE > 1:
		raiseError('Resizable append requires mpio=True when using multiple MPI ranks!')
	block_size = h5_validate_resizable_append_input(xyz,varDict,fieldDict,ordering,point,ptable,nopartition)
	capacity   = h5_resizable_append_capacity(block_size,append_total_size)
	if mpio and MPI_SIZE > 1:
		h5_append_dset_resizable_mpio(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable,nopartition,block_size,capacity)
	else:
		h5_append_dset_resizable_serial(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable,nopartition,block_size,capacity)


def h5_append_dset_resizable_serial(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable,nopartition,block_size,requested_capacity):
	r'''
	Append one block to resizable arrays, opening the file in serial.

	Called by :func:`h5_append_dset_resizable`.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables of the block, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields of the block, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
		nopartition (bool): Whether the rows are stored by their global index.
		block_size (int): Number of entries of the block.
		requested_capacity (int): Requested physical capacity.
	'''
	file = h5py.File(fname,mode)
	h5_append_dset_resizable_file(file,xyz,varDict,fieldDict,ordering,point,ptable,nopartition,block_size,requested_capacity)
	# A serial file has no repeated points, so any number of ranks can read it
	file['DATASET'].attrs['NOPARTITION'] = True
	file.close()


def h5_append_dset_resizable_mpio(fname,mode,xyz,varDict,fieldDict,ordering,point,ptable,nopartition,block_size,requested_capacity):
	r'''
	Append one block to resizable arrays, opening the file in parallel.

	Called by :func:`h5_append_dset_resizable`. All the ranks take part in the
	metadata operations, and each one writes the field rows it holds.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables of the block, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields of the block, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
		nopartition (bool): Whether the rows are stored by their global index.
		block_size (int): Number of entries of the block.
		requested_capacity (int): Requested physical capacity.
	'''
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM)
	h5_append_dset_resizable_file(file,xyz,varDict,fieldDict,ordering,point,ptable,nopartition,block_size,requested_capacity)
	file.close()


def h5_append_dset_resizable_file(file,xyz,varDict,fieldDict,ordering,point,ptable,nopartition,block_size,requested_capacity):
	r'''
	Create or extend the resizable append arrays of an open file and write one block.

	The cursor is committed only after the data and the ``vars`` lengths have
	been flushed (a parallel flush syncs every rank), so if a write is
	interrupted, the next append overwrites the uncommitted entries.

	Args:
		file (h5py.File): Open file, serial or parallel.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		varDict (dict): Variables of the block, ``{'name': {'idim': int, 'value': np.ndarray}}``.
		fieldDict (dict): Fields of the block, ``{'name': {'ndim': int, 'value': np.ndarray}}``.
		ordering (np.ndarray): Global index of each local point (npoints,).
		point (bool): Whether the data is on points (True) or cells (False).
		ptable (PartitionTable): Partition table of the data.
		nopartition (bool): Whether the rows are stored by their global index.
		block_size (int): Number of entries of the block.
		requested_capacity (int): Requested physical capacity.
	'''
	new_dataset = not 'DATASET' in file
	if not 'Version' in file.attrs:
		if not new_dataset: raiseError('HDF5 file version is missing!')
		file.attrs['Version'] = PYLOM_H5_VERSION
	version = tuple(file.attrs['Version'])
	if not version == PYLOM_H5_VERSION:
		raiseError('File version <%s> not matching the tool version <%s>!'%(str(file.attrs['Version']),str(PYLOM_H5_VERSION)))
	if new_dataset:
		group = file.create_group('DATASET')
		if nopartition:
			h5_save_points_nopartition(group,xyz,ordering,ptable,point)
		else:
			h5_save_points(group,xyz,ordering,ptable,point)
		group.attrs[H5_APPEND_MODE]        = np.bytes_(H5_RESIZABLE_APPEND)
		group.attrs[H5_APPEND_CURSOR]      = np.int64(0)
		group.attrs[H5_APPEND_BLOCK_SIZE]  = np.int64(block_size)
		group.attrs[H5_APPEND_NOPARTITION] = np.uint8(bool(nopartition))
		h5_create_resizable_variable_datasets(group,varDict,requested_capacity,block_size)
		h5_create_resizable_field_datasets(group,fieldDict,requested_capacity,block_size)
	group = file['DATASET']
	cursor,capacity = h5_validate_resizable_append_group(group,xyz,varDict,fieldDict,point,nopartition,block_size)
	end             = cursor + block_size
	capacity_new    = max(capacity,requested_capacity,end)
	if capacity_new > capacity:
		h5_resize_resizable_append_datasets(group,varDict,fieldDict,capacity_new)
	# Raw data writes may be independent; all metadata operations remain collective.
	h5_fill_resizable_append_datasets(group,varDict,fieldDict,ordering,point,ptable,nopartition,cursor,end)
	if MPI_RANK == 0:
		for var in sorted(fieldDict.keys()):
			group['FIELDS'][var]['vars'][0] = end
	file.flush()
	# Commit the authoritative cursor last (collective); closing the file flushes it
	group.attrs.modify(H5_APPEND_CURSOR,np.int64(end))


@cr('h5IO.load_dset')
def h5_load_dset(fname,ptable=None,mpio=True):
	r'''
	Load a dataset from an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the file.
		ptable (PartitionTable, optional): Partition table to read the data with; a table with nodes (e.g. from a mesh) reads those points. A new even split is used when None, when it does not match the number of ranks, or when its counts do not add up to the rows in the file (default: ``None``).
		mpio (bool, optional): Use parallel IO when running on several ranks; otherwise every rank opens the file on its own (default: ``True``).

	Returns:
		tuple: Local coordinates xyz, global index of each local point, whether the data is on points, partition table, variables and fields.
	'''
	# Open file for reading
	file = h5py.File(fname,'r',driver='mpio',comm=MPI_COMM) if mpio and not MPI_SIZE == 1 else h5py.File(fname,'r')
	# Check the file version
	version = tuple(file.attrs['Version'])
	if not version == PYLOM_H5_VERSION:
		raiseError('File version <%s> not matching the tool version <%s>!'%(str(file.attrs['Version']),str(PYLOM_H5_VERSION)))
	# Open the dataset group
	group  = file['DATASET']
	# Read dataset size
	npoints,point = h5_load_dset_size(group)
	# Are we reading for the same number of partitions?
	if ptable is None or not ptable.check_split():
		# Redo the partitions table
		ptable = PartitionTable.new(MPI_SIZE,npoints,npoints)
	elif ptable.nodes is None and not int(np.sum(ptable.Points if point else ptable.Elements)) == npoints:
		# The table counts rows the file does not have (e.g. the points repeated between
		# partitions, in a file saved without them): split the file evenly instead
		ptable = PartitionTable.new(ptable.n_partitions,npoints,npoints,has_master=ptable.has_master)
	# Read the points
	xyz, order = h5_load_points(group,ptable,point)
	# The fields hold the rows of the local points
	npoints = xyz.shape[0]
	# Figure out how many partitions we have
	# (appended parts are numbered from 0, also when there is only one; a plain save
	# and the resizable append write a single unnumbered group)
	npart   = int(np.sum([key.startswith('VARIABLES_') for key in group.keys()]))
	# Read the variables
	varDict   = h5_load_variables_single(group) if npart == 0 else h5_load_variables_multi(group,npart)
	fieldDict = h5_load_fields_single(group,npoints,ptable,point) if npart == 0 else h5_load_fields_multi(group,npoints,ptable,point,npart)
	file.close()
	return xyz, order, point, ptable, varDict, fieldDict


@cr('h5IO.save_mesh')
def h5_save_mesh(fname,mtype,xyz,conec,eltype,cellO,pointO,ptable,mode='w',mpio=True,nopartition=False):
	r'''
	Save a mesh to an HDF5 file, in serial or in parallel.

	Args:
		fname (str): Path of the file.
		mtype (str): Mesh type, ``'STRUCT2D'``, ``'STRUCT3D'`` or ``'UNSTRUCT'``.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		conec (np.ndarray): Local connectivity (ncells,nnodcell).
		eltype (np.ndarray): Element type of each local cell (ncells,).
		cellO (np.ndarray): Global index of each local cell (ncells,).
		pointO (np.ndarray): Global index of each local point (npoints,).
		ptable (PartitionTable): Partition table of the mesh.
		mode (str, optional): Mode to open the file (default: ``'w'``).
		mpio (bool, optional): Use parallel IO when running on several ranks (default: ``True``).
		nopartition (bool, optional): Save without repeated points, so any number of ranks can read the file; parallel IO only (default: ``False``).
	'''
	if mpio and not MPI_SIZE == 1:
		h5_save_mesh_mpio(fname,mode,mtype,xyz,conec,eltype,cellO,pointO,ptable,nopartition)
	else:
		h5_save_mesh_serial(fname,mode,mtype,xyz,conec,eltype,cellO,pointO,ptable)

def h5_save_mesh_serial(fname,mode,mtype,xyz,conec,eltype,cellO,pointO,ptable):
	r'''
	Save a mesh to an HDF5 file in serial; the file can be read on any number of ranks.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		mtype (str): Mesh type, ``'STRUCT2D'``, ``'STRUCT3D'`` or ``'UNSTRUCT'``.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		conec (np.ndarray): Local connectivity (ncells,nnodcell).
		eltype (np.ndarray): Element type of each local cell (ncells,).
		cellO (np.ndarray): Global index of each local cell (ncells,).
		pointO (np.ndarray): Global index of each local point (npoints,).
		ptable (PartitionTable): Partition table of the mesh.
	'''
	# Open file for writing
	file = h5py.File(fname,mode)
	file.attrs['Version'] = PYLOM_H5_VERSION
	# Store partition table
	h5_save_partition(file,ptable)
	# Create dataset group
	group = file.create_group('MESH')
	# Save mesh
	h5_save_meshes(group,mtype,xyz,conec,eltype,cellO,pointO,ptable)
	# A serial file has no repeated points, so any number of ranks can read it
	# (set after h5_save_meshes, which marks the file as partitioned)
	group.attrs['NOPARTITION'] = True
	group.attrs['PARTS']       = ptable.n_partitions
	file.close()

def h5_save_mesh_mpio(fname,mode,mtype,xyz,conec,eltype,cellO,pointO,ptable,nopartition):
	r'''
	Save a mesh to an HDF5 file in parallel.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		mtype (str): Mesh type, ``'STRUCT2D'``, ``'STRUCT3D'`` or ``'UNSTRUCT'``.
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		conec (np.ndarray): Local connectivity (ncells,nnodcell).
		eltype (np.ndarray): Element type of each local cell (ncells,).
		cellO (np.ndarray): Global index of each local cell (ncells,).
		pointO (np.ndarray): Global index of each local point (npoints,).
		ptable (PartitionTable): Partition table of the mesh.
		nopartition (bool): Save without repeated points, so any number of ranks can read the file.
	'''
	# Open file
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM)
	file.attrs['Version'] = PYLOM_H5_VERSION
	# Store partition table
	h5_save_partition(file,ptable)
	# Create dataset group
	group = file.create_group('MESH')
	group.attrs['NOPARTITION'] = nopartition 
	group.attrs['PARTS']       = ptable.n_partitions
	# Save mesh
	h5_save_meshes(group,mtype,xyz,conec,eltype,cellO,pointO,ptable) if not nopartition else h5_save_meshes_nopartition(group,mtype,xyz,conec,eltype,cellO,pointO,ptable)
	file.close()


@cr('h5IO.load_mesh')
def h5_load_mesh(fname,mpio=True):
	r'''
	Load a mesh from an HDF5 file, in serial or in parallel.

	A file without repeated points (saved in serial, or in parallel with
	``nopartition=True``) is repartitioned for the current number of ranks;
	a file saved in parallel with repeated points needs the same number of ranks.

	Args:
		fname (str): Path of the file.
		mpio (bool, optional): Use parallel IO when running on several ranks; otherwise every rank opens the file on its own (default: ``True``).

	Returns:
		tuple: Mesh type, local coordinates, local connectivity, element types, global cell indices, global point indices and partition table.
	'''
	# Open file for reading
	file = h5py.File(fname,'r',driver='mpio',comm=MPI_COMM) if mpio and not MPI_SIZE == 1 else h5py.File(fname,'r')
	# Check the file version
	version = tuple(file.attrs['Version'])
	if not version == PYLOM_H5_VERSION:
		raiseError('File version <%s> not matching the tool version <%s>!'%(str(file.attrs['Version']),str(PYLOM_H5_VERSION)))
	# Read partition table
	ptable = h5_load_partition(file)
	if not 'MESH' in file.keys(): raiseError('Mesh not present in dataset!')
	group = file['MESH']
	# A file without repeated points does not follow the stored partition table (its
	# point counts include the repeated points), so it is repartitioned; only a file
	# of one partition read on one rank is read as stored
	repart = group.attrs.get('NOPARTITION',True) and not (ptable.n_partitions == 1 and MPI_SIZE == 1)
	if repart:
		# Read the number of elements and points to compute
		# the new partition table
		npoints, ncells = h5_load_meshes_size(group)
		# Redo the partitions table
		ptable = PartitionTable.new(MPI_SIZE,ncells,npoints)
	# Read the mesh
	mtype,xyz,conec,eltype,cellO,pointO = h5_load_meshes(group,ptable,repart)
	# Close the file
	file.close()
	return mtype, xyz, conec, eltype, cellO, pointO, ptable

@cr('h5IO.save_QR')
def h5_save_QR(fname,Q,Y,B,ptable,nvars=1,pointData=True,mode='w'):
	r'''
	Save the matrices of a QR factorization to an HDF5 file.

	Args:
		fname (str): Path of the file.
		Q (np.ndarray): Local rows of Q, or None to skip it.
		Y (np.ndarray): Local rows of the randomized sketch, or None to skip it.
		B (np.ndarray): R, or B of a randomized QR, or None to skip it; the same on every rank.
		ptable (PartitionTable): Partition table of the data.
		nvars (int, optional): Number of variables stacked in the data (default: ``1``).
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		mode (str, optional): Mode to open the file, ``'w'`` to overwrite it or ``'a'`` to add to it; in append mode the version and partition table are not written again (default: ``'w'``).
	'''
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,mode)
	# Store attributes and partition table
	if not mode == 'a':
		file.attrs['Version'] = PYLOM_H5_VERSION
		# Store partition table
		h5_save_partition(file,ptable)
	# Now create a QR group
	group = file.create_group('QR')
	# Create the datasets for U, S and V
	group.create_dataset('pointData',(1,),dtype='u1',data=pointData)
	group.create_dataset('n_variables',(1,),dtype='u1',data=nvars)
	Qsize = (mpi_reduce(Q.shape[0],op='sum',all=True),Q.shape[1]) if Q is not None else None
	Ysize = (mpi_reduce(Y.shape[0],op='sum',all=True),Y.shape[1]) if Y is not None else None
	dsetQ = group.create_dataset('Q',Qsize,dtype=Q.dtype)         if Q is not None else None
	dsetY = group.create_dataset('Y',Ysize,dtype=Y.dtype)         if Y is not None else None
	dsetB = group.create_dataset('B',B.shape,dtype=B.dtype)       if B is not None else None
	# Store S and U that are repeated across the ranks
	# So it is enough that one rank stores them
	if is_rank_or_serial(0):
		if dsetB is not None: dsetB[:] = B 
	# Store U in parallel
	istart, iend = ptable.partition_bounds(MPI_RANK,ndim=nvars,points=pointData)
	if dsetQ is not None: h5_write_rows(dsetQ,istart,Q)
	if dsetY is not None: h5_write_rows(dsetY,istart,Y)
	file.close()

@cr('h5IO.load_QR')
def h5_load_QR(fname,vars,ptable=None):
	r'''
	Load matrices of a QR factorization from an HDF5 file.

	Args:
		fname (str): Path of the file.
		vars (list): Matrices to load, any of ``'Q'``, ``'Y'`` and ``'B'``.
		ptable (PartitionTable, optional): Partition table to read the distributed array with; the one in the file when None (default: ``None``).

	Returns:
		list: The requested matrices, in the order Q, Y, B.
	'''
	file = h5py.File(fname,'r',driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,'r')
	# Check the file version
	version = tuple(file.attrs['Version'])
	if not version == PYLOM_H5_VERSION:
		raiseError('File version <%s> not matching the tool version <%s>!'%(str(file.attrs['Version']),str(PYLOM_H5_VERSION)))
	# Read the requested variables S, V
	varList = []
	if 'Q' in vars:
		# Check if we need to read the partition table
		if ptable is None: ptable = h5_load_partition(file)
		# Read
		nvars = int(file['QR']['n_variables'][0])
		point = bool(file['QR']['pointData'][0])
		istart, iend = ptable.partition_bounds(MPI_RANK,ndim=nvars,points=point)
		varList.append(h5_read_rows(file['QR']['Q'],np.s_[istart:iend]))
	if 'Y' in vars:
		# Check if we need to read the partition table
		if ptable is None: ptable = h5_load_partition(file)
		# Read
		nvars = int(file['QR']['n_variables'][0])
		point = bool(file['QR']['pointData'][0])
		istart, iend = ptable.partition_bounds(MPI_RANK,ndim=nvars,points=point)
		varList.append(h5_read_rows(file['QR']['Y'],np.s_[istart:iend]))
	if 'B' in vars: varList.append( file['QR']['B'][:,:])
	# Return
	file.close()
	return varList

@cr('h5IO.save_POD')
def h5_save_POD(fname,U,S,V,ptable,nvars=1,pointData=True,mode='w'):
	r'''
	Save POD results to an HDF5 file.

	Args:
		fname (str): Path of the file.
		U (np.ndarray): Local rows of the spatial modes, or None to skip them.
		S (np.ndarray): Singular values, or None to skip them.
		V (np.ndarray): Temporal coefficients, or None to skip them.
		ptable (PartitionTable): Partition table of the data.
		nvars (int, optional): Number of variables stacked in the data (default: ``1``).
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		mode (str, optional): Mode to open the file, ``'w'`` to overwrite it or ``'a'`` to add to it; in append mode the version and partition table are not written again (default: ``'w'``).
	'''
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,mode)
	# Store attributes and partition table
	if not mode == 'a':
		file.attrs['Version'] = PYLOM_H5_VERSION
		# Store partition table
		h5_save_partition(file,ptable)
	# Now create a POD group
	group = file.create_group('POD')
	# Create the datasets for U, S and V
	group.create_dataset('pointData',(1,),dtype='u1',data=pointData)
	group.create_dataset('n_variables',(1,),dtype='u1',data=nvars)
	Usize = (mpi_reduce(U.shape[0],op='sum',all=True),U.shape[1]) if U is not None else None
	dsetU = group.create_dataset('U',Usize,dtype=U.dtype)   if U is not None else None
	dsetS = group.create_dataset('S',S.shape,dtype=S.dtype) if S is not None else None
	dsetV = group.create_dataset('V',V.shape,dtype=V.dtype) if V is not None else None
	# Store S and U that are repeated across the ranks
	# So it is enough that one rank stores them
	if is_rank_or_serial(0):
		if dsetS is not None: dsetS[:] = S
		if dsetV is not None: dsetV[:] = V 
	# Store U in parallel
	istart, iend = ptable.partition_bounds(MPI_RANK,ndim=nvars,points=pointData)
	if dsetU is not None: dsetU[istart:iend,:] = U
	file.close()

@cr('h5IO.load_POD')
def h5_load_POD(fname,vars,nmod,ptable=None):
	r'''
	Load POD results from an HDF5 file.

	Args:
		fname (str): Path of the file.
		vars (list): Arrays to load, any of ``'U'``, ``'S'`` and ``'V'``.
		nmod (int): Number of modes to load; -1 loads them all.
		ptable (PartitionTable, optional): Partition table to read the distributed array with; the one in the file when None (default: ``None``).

	Returns:
		list: The requested arrays, in the order U, S, V.
	'''
	file = h5py.File(fname,'r',driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,'r')
	# Check the file version
	version = tuple(file.attrs['Version'])
	if not version == PYLOM_H5_VERSION:
		raiseError('File version <%s> not matching the tool version <%s>!'%(str(file.attrs['Version']),str(PYLOM_H5_VERSION)))
	# Read the requested variables S, V
	varList = []
	if 'U' in vars:
		# Check if we need to read the partition table
		if ptable is None: ptable = h5_load_partition(file)
		# Read
		nvars = int(file['POD']['n_variables'][0])
		point = bool(file['POD']['pointData'][0])
		istart, iend = ptable.partition_bounds(MPI_RANK,ndim=nvars,points=point)
		varList.append(file['POD']['U'][istart:iend,:] if nmod < 0 else file['POD']['U'][istart:iend,:nmod])
	if 'S' in vars: varList.append( file['POD']['S'][:] if nmod < 0 else  file['POD']['S'][:nmod] )
	if 'V' in vars: varList.append( file['POD']['V'][:,:] if nmod < 0 else file['POD']['V'][:nmod,:] )
	# Return
	file.close()
	return varList


# Statistics of DMD.runBOP: arrays repeated across the ranks and scalar attributes
BOP_SERIAL = ('alpha','alpha_std','alphaReal_std','alphaImag_std','b_std','alpha_trials','b_trials')
BOP_ATTRS  = ('dt','ntrials','nconverged','seed')

@cr('h5IO.save_DMD')
def h5_save_DMD(fname,muReal,muImag,Phi,bJov,ptable,nvars=1,pointData=True,mode='w',stats=None):
	r'''
	Save DMD results to an HDF5 file.

	Args:
		fname (str): Path of the file.
		muReal (np.ndarray): Real part of the eigenvalues (K,).
		muImag (np.ndarray): Imaginary part of the eigenvalues (K,).
		Phi (np.ndarray): Local rows of the modes (M,K).
		bJov (np.ndarray): Amplitudes (K,).
		ptable (PartitionTable): Partition table of the data.
		nvars (int, optional): Number of variables stacked in the data (default: ``1``).
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		mode (str, optional): Mode to open the file, ``'w'`` to overwrite it or ``'a'`` to add to it; in append mode the version and partition table are not written again (default: ``'w'``).
		stats (dict, optional): Statistics of DMD.runBOP, stored in the group DMD/BOP (default: ``None``).
	'''
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,mode)
	# Store attributes and partition table
	if not mode == 'a':
		file.attrs['Version'] = PYLOM_H5_VERSION
		# Store partition table
		h5_save_partition(file,ptable)
	# Now create a DMD group
	group = file.create_group('DMD')
	# Create the datasets for U, S and V
	group.create_dataset('pointData',(1,),dtype='u1',data=pointData)
	group.create_dataset('n_variables',(1,),dtype='u1',data=nvars)
	Phisz = (mpi_reduce(Phi.shape[0],op='sum',all=True),Phi.shape[1])
	dsPhi = group.create_dataset('Phi',Phisz,dtype=Phi.dtype)
	dsMu  = group.create_dataset('Mu',(muReal.shape[0],2),dtype=muReal.dtype)
	dsJov = group.create_dataset('bJov',bJov.shape,dtype=bJov.dtype)
	# Store S and U that are repeated across the ranks
	# So it is enough that one rank stores them
	if is_rank_or_serial(0):
		dsMu[:,0] = muReal
		dsMu[:,1] = muImag
		dsJov[:]  = bJov
	# Store U in parallel
	istart, iend = ptable.partition_bounds(MPI_RANK,ndim=nvars,points=pointData)
	dsPhi[istart:iend,:] = Phi
	# Statistics of BOP-DMD: the arrays repeated across the ranks are written by one rank,
	# the standard deviation of the modes in parallel like Phi
	if stats is not None:
		bop    = group.create_group('BOP')
		serial = {k:np.asarray(stats[k]) for k in BOP_SERIAL}
		dsets  = {k:bop.create_dataset(k,v.shape,dtype=v.dtype) for k,v in serial.items()}
		dsStd  = bop.create_dataset('Phi_std',Phisz,dtype=stats['Phi_std'].dtype)
		for k in BOP_ATTRS: bop.attrs[k] = stats[k]
		if is_rank_or_serial(0):
			for k,v in serial.items(): dsets[k][...] = v
		dsStd[istart:iend,:] = stats['Phi_std']
	file.close()

@cr('h5IO.load_DMD')
def h5_load_DMD(fname,vars,nmod,ptable=None):
	r'''
	Load DMD results from an HDF5 file.

	Args:
		fname (str): Path of the file.
		vars (list): Arrays to load, any of ``'Phi'``, ``'mu'`` (real and imaginary parts), ``'bJov'`` and ``'stats'`` (the statistics of DMD.runBOP, as a dict).
		nmod (int): Number of modes to load; -1 loads them all.
		ptable (PartitionTable, optional): Partition table to read the distributed arrays with; the one in the file when None (default: ``None``).

	Returns:
		list: The requested arrays, in the order Phi, muReal, muImag, bJov, stats.
	'''
	file = h5py.File(fname,'r',driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,'r')
	# Check the file version
	version = tuple(file.attrs['Version'])
	if not version == PYLOM_H5_VERSION:
		raiseError('File version <%s> not matching the tool version <%s>!'%(str(file.attrs['Version']),str(PYLOM_H5_VERSION)))
	# Read the requested variables S, V
	varList = []
	if 'Phi' in vars:
		# Check if we need to read the partition table
		if ptable is None: ptable = h5_load_partition(file)
		# Read
		nvars = int(file['DMD']['n_variables'][0])
		point = bool(file['DMD']['pointData'][0])
		istart, iend = ptable.partition_bounds(MPI_RANK,ndim=nvars,points=point)
		varList.append( file['DMD']['Phi'][istart:iend,:] if nmod < 0 else file['DMD']['Phi'][istart:iend,:nmod] )
	if 'mu' in vars: 
		mu = file['DMD']['Mu'][:,:] if nmod < 0 else file['DMD']['Mu'][:nmod,:]
		varList.append(mu[:,0].copy()) # Real
		varList.append(mu[:,1].copy()) # Imag
	if 'bJov' in vars: varList.append( file['DMD']['bJov'][:] if nmod < 0 else file['DMD']['bJov'][:nmod] )
	if 'stats' in vars:
		if 'BOP' not in file['DMD']: raiseError('File <%s> has no BOP-DMD statistics; save them with stats=...'%fname)
		bop = file['DMD']['BOP']
		if ptable is None: ptable = h5_load_partition(file)
		nvars = int(file['DMD']['n_variables'][0])
		point = bool(file['DMD']['pointData'][0])
		istart, iend = ptable.partition_bounds(MPI_RANK,ndim=nvars,points=point)
		mod   = slice(None) if nmod < 0 else slice(0,nmod)
		stats = {k:(bop[k][:,mod] if bop[k].ndim == 2 else bop[k][mod]) for k in BOP_SERIAL}
		stats['Phi_std'] = bop['Phi_std'][istart:iend,mod]
		for k in BOP_ATTRS: stats[k] = bop.attrs[k].item()
		varList.append(stats)
	# Return
	file.close()
	return varList

@cr('h5IO.save_VAE')
def h5_save_VAE(fname, kld, mse, val_loss, train_loss_avg, corrcoef, mode='w'):
	r'''
	Save the training history of a variational autoencoder to an HDF5 file.

	Args:
		fname (str): Path of the file.
		kld (np.ndarray): Kullback-Leibler divergence per epoch.
		mse (np.ndarray): Mean squared error per epoch.
		val_loss (np.ndarray): Validation loss per epoch.
		train_loss_avg (np.ndarray): Average training loss per epoch.
		corrcoef (np.ndarray): Correlation coefficients.
		mode (str, optional): Mode to open the file (default: ``'w'``).
	'''
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,mode)
	# Now create a VAE group
	group = file.create_group('VAE')
	# Store the losses in their own precision (an unsigned byte truncates them)
	group.create_dataset('kld',data=np.asarray(kld))
	group.create_dataset('mse',data=np.asarray(mse))
	group.create_dataset('val_loss',data=np.asarray(val_loss))
	group.create_dataset('train_loss_avg',data=np.asarray(train_loss_avg))
	group.create_dataset('correlation',data=np.asarray(corrcoef))
	file.close()

def h5_save_SPOD(fname,L,P,f,ptable,nvars=1,pointData=True,mode='w',A=None):
	r'''
	Save SPOD results to an HDF5 file.

	Args:
		fname (str): Path of the file.
		L (np.ndarray): Modal energy (nf,nBlks).
		P (np.ndarray): Local rows of the modes (M*nBlks,nf).
		f (np.ndarray): Frequencies (nf,).
		ptable (PartitionTable): Partition table of the data.
		nvars (int, optional): Number of variables stacked in the data (default: ``1``).
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		mode (str, optional): Mode to open the file, ``'w'`` to overwrite it or ``'a'`` to add to it; in append mode the version and partition table are not written again (default: ``'w'``).
		A (np.ndarray, optional): Block expansion coefficients (nBlks*nBlks,nf), the same on every rank; not saved when None (default: ``None``).
	'''
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,mode)
	# Store attributes and partition table
	if not mode == 'a':
		file.attrs['Version'] = PYLOM_H5_VERSION
		# Store partition table
		h5_save_partition(file,ptable)
	# Get number of blocks
	nblocks = L.shape[1]
	# Now create a POD group
	group = file.create_group('SPOD')
	# Create the datasets for U, S and V
	group.create_dataset('pointData',(1,),dtype='u1',data=pointData)
	group.create_dataset('n_variables',(1,),dtype='u1',data=nvars)
	group.create_dataset('n_blocks',(1,),dtype='i4',data=nblocks)
	Psz = (mpi_reduce(P.shape[0],op='sum',all=True),P.shape[1])
	dsP = group.create_dataset('P',Psz,dtype=P.dtype)
	dsL = group.create_dataset('L',L.shape,dtype=L.dtype)
	dsf = group.create_dataset('f',f.shape,dtype=f.dtype)
	dsA = group.create_dataset('A',A.shape,dtype=A.dtype) if not A is None else None
	# Store L, f and A that are repeated across the ranks (nblocks,nfreq)
	# So it is enough that one rank stores them
	if is_rank_or_serial(0):
		dsL[:,:] = L
		dsf[:]   = f
		if not A is None: dsA[:,:] = A
	# Store P in parallel (nblocks*nvars*npoints,nfreq)
	istart, iend = ptable.partition_bounds(MPI_RANK,ndim=nvars*nblocks,points=pointData)
	dsP[istart:iend,:] = P
	file.close()

def h5_load_SPOD(fname,vars,nmod,ptable=None):
	r'''
	Load SPOD results from an HDF5 file.

	Args:
		fname (str): Path of the file.
		vars (list): Arrays to load, any of ``'L'``, ``'P'``, ``'f'`` and ``'A'`` (only if it was saved).
		nmod (int): Number of modes (frequencies) of P and A to load; -1 loads them all.
		ptable (PartitionTable, optional): Partition table to read the distributed array with; the one in the file when None (default: ``None``).

	Returns:
		list: The requested arrays, in the order L, P, f, A.
	'''
	file = h5py.File(fname,'r',driver='mpio',comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(fname,'r')
	# Check the file version
	version = tuple(file.attrs['Version'])
	if not version == PYLOM_H5_VERSION:
		raiseError('File version <%s> not matching the tool version <%s>!'%(str(file.attrs['Version']),str(PYLOM_H5_VERSION)))
	# Read the requested variables S, V
	# Same order as SPOD.run and SPOD.save: L, P, f
	varList = []
	if 'L' in vars: 
		varList.append( file['SPOD']['L'][:,:] )
	if 'P' in vars:
		# Check if we need to read the partition table
		if ptable is None: ptable = h5_load_partition(file)
		# Read
		nvars   = int(file['SPOD']['n_variables'][0])
		nblocks = int(file['SPOD']['n_blocks'][0])
		point   = bool(file['SPOD']['pointData'][0])
		istart, iend = ptable.partition_bounds(MPI_RANK,ndim=nvars*nblocks,points=point)
		varList.append( file['SPOD']['P'][istart:iend,:] if nmod < 0 else file['SPOD']['P'][istart:iend,:nmod] )
	if 'f' in vars: 
		varList.append( file['SPOD']['f'][:] )
	if 'A' in vars and 'A' in file['SPOD']:
		# The leading nmod frequencies (columns), as for P; all the ranks are
		# kept, as reconstruct needs them. Sliced while reading, so the array
		# is contiguous
		varList.append( file['SPOD']['A'][:,:] if nmod < 0 else file['SPOD']['A'][:,:nmod] )
	# Return
	file.close()
	return varList

@cr('io.create_compressed')
def h5_create_compressed(fname:str,basedir:str,r:int,nmod:int,nvars:int,nlayers:int,conv_chan:int,kernel:int,nAEsG:int,nptxAE:int,dtype:np.dtype):
	r'''
	Create the HDF5 file of a Q matrix compressed with GAVI.

	The file holds the scalers (``STATS``), the decoder parameters (``DECODER``)
	and the factorized latent spaces (``LATENTS``) of every autoencoder; the
	datasets are filled later with h5_flush_compressed. The compression method is described in the paper below.

	Eiximeno, B., Miró, A., Kumar, V., Encinar, M. P., Rodríguez, I., & Lehmkuhl, O. (2026).
	Towards a co-processing strategy for data compression of turbulent flows using geometry
	agnostic variational-autoencoders. Journal of Physics: Conference Series, 3230, 012016.
	https://doi.org/10.1088/1742-6596/3230/1/012016

	Args:
		fname (str): Name of the file, without the .h5 extension.
		basedir (str): Directory of the file.
		r (int): Truncation of the latent space.
		nmod (int): Number of modes being compressed.
		nvars (int): Number of variables being compressed.
		nlayers (int): Number of convolutional layers of the decoder.
		conv_chan (int): Number of convolutional channels of each layer of the decoder.
		kernel (int): Kernel size of the convolutions.
		nAEsG (int): Total number of autoencoders.
		nptxAE (int): Number of points of each autoencoder.
		dtype (np.dtype): Precision of the stored arrays.
	'''
	file  = h5py.File(os.path.join(basedir, '%s.h5' % fname), mode="w", driver='mpio', comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(os.path.join(basedir, '%s.h5' % fname), mode="w")
	stats = file.create_group("STATS")
	stats.create_dataset("mean", shape=(nAEsG,nvars), dtype=dtype)
	stats.create_dataset("std",  shape=(nAEsG,nvars), dtype=dtype)
	decod = file.create_group("DECODER")
	decod.create_dataset("weights", shape=(nAEsG,conv_chan,nvars,kernel), dtype=dtype)
	decod.create_dataset("biases", shape=(nAEsG,nvars), dtype=dtype)
	lats  = file.create_group("LATENTS")
	lats.create_dataset("Q",  shape=(nAEsG,int(nmod/2**nlayers)*conv_chan,r), dtype=dtype)
	lats.create_dataset("B", shape=(nAEsG,r,nptxAE), dtype=dtype)

	file.close()

@cr('io.flush_compressed')
def h5_flush_compressed(fname:str,basedir:str,ist:int,ien:int,means:np.ndarray,stds:np.ndarray,weights:np.ndarray,biases:np.ndarray,Q:np.ndarray,B:np.ndarray):
	r'''
	Write the results of some autoencoders in a file created by h5_create_compressed. The compression method is described in the paper below.

	Eiximeno, B., Miró, A., Kumar, V., Encinar, M. P., Rodríguez, I., & Lehmkuhl, O. (2026).
	Towards a co-processing strategy for data compression of turbulent flows using geometry
	agnostic variational-autoencoders. Journal of Physics: Conference Series, 3230, 012016.
	https://doi.org/10.1088/1742-6596/3230/1/012016

	Args:
		fname (str): Name of the file, without the .h5 extension.
		basedir (str): Directory of the file.
		ist (int): First autoencoder of this rank.
		ien (int): Last autoencoder of this rank (excluded).
		means (np.ndarray): Means of the compressed data.
		stds (np.ndarray): Standard deviations of the compressed data.
		weights (np.ndarray): Weights of the decoders.
		biases (np.ndarray): Biases of the decoders.
		Q (np.ndarray): Q matrices of the factorized latent vectors.
		B (np.ndarray): B matrices of the factorized latent vectors.
	'''
	file  = h5py.File(os.path.join(basedir, '%s.h5' % fname), mode="a", driver='mpio', comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(os.path.join(basedir, '%s.h5' % fname), mode="a")
	file['STATS/mean'][ist:ien,:] = means
	file['STATS/std'][ist:ien,:]  = stds
	file['DECODER/weights'][ist:ien,:,:,:] = weights
	file['DECODER/biases'][ist:ien,:]      = biases
	file['LATENTS/Q'][ist:ien,:,:]  = Q
	file['LATENTS/B'][ist:ien,:,:] = B

	file.close()
	

@cr('io.load_compressed')
def h5_load_compressed(fname:str, basedir:str, ptable:PartitionTable, nelxAE:int):
	r'''
	Load the data needed to decompress a Q matrix compressed with GAVI. The compression method is described in the paper below.

	Eiximeno, B., Miró, A., Kumar, V., Encinar, M. P., Rodríguez, I., & Lehmkuhl, O. (2026).
	Towards a co-processing strategy for data compression of turbulent flows using geometry
	agnostic variational-autoencoders. Journal of Physics: Conference Series, 3230, 012016.
	https://doi.org/10.1088/1742-6596/3230/1/012016

	Args:
		fname (str): Name of the file, with its extension.
		basedir (str): Directory of the file.
		ptable (PartitionTable): Partition of the mesh where the data is decompressed.
		nelxAE (int): Number of cells of each autoencoder.

	Returns:
		tuple: Means and standard deviations of the inputs, weights and biases of the decoders, and the Q and B matrices of the factorized latent spaces of the autoencoders of this rank.
	'''
	ist,ien = ptable.partition_bounds(MPI_RANK,points=False)
	ist,ien = int(ist/nelxAE), int(ien/nelxAE)
	file    = h5py.File(os.path.join(basedir,fname), mode="r", driver='mpio', comm=MPI_COMM) if not MPI_SIZE == 1 else h5py.File(os.path.join(basedir,fname), mode="r")
	Qmeans  = file['/STATS/mean'][ist:ien,:]
	Qstds   = file['/STATS/std'][ist:ien,:]
	weights = file['/DECODER/weights'][ist:ien,:,:,:]
	biases  = file['/DECODER/biases'][ist:ien,:]
	Q       = file['/LATENTS/Q'][ist:ien,:,:]
	B       = file['/LATENTS/B'][ist:ien,:,:]
	file.close()

	return Qmeans, Qstds, weights, biases, Q, B


def _h5_prep_numeric_features(features_dict):
	r'''
	Check that the features of a graph are numeric, as arrays in their own precision.

	Args:
		features_dict (dict): Features by name.

	Returns:
		dict: The same features, as np.ndarray.
	'''
	out = {}
	for name, arr in features_dict.items():
		a = np.asarray(arr)
		if a.dtype == np.dtype('O') or a.dtype.kind in ('U', 'S'):
			raiseError(f"Feature '{name}' has non-numeric dtype={a.dtype}. Move it to METADATA or drop it.")
		out[name] = a
	return out

def _h5_decode_bytes_list(values):
	r'''
	Decode a list of bytes or strings to a list of strings. This is used to decode the feature names stored as byte strings in HDF5 attributes.

	Args:
		values (list): Bytes or strings.

	Returns:
		list: The strings.
	'''
	out = []
	for v in values:
		if isinstance(v, (bytes, bytearray)):
			out.append(v.decode('utf8'))
		else:
			out.append(str(v))
	return out


@cr('io.save_graph_serial')
def h5_save_graph_serial(
	fname,
	num_nodes,
	num_edges,
	edge_index,
	node_features_dict,
	edge_features_dict,
	mode='w',
):
	r'''
	Save a graph to an HDF5 file in serial, with a flat schema.

	The file holds a group ``/GRAPH`` with the attribute ``schema = 'graph_flat_v2'``
	and the datasets ``numNodes`` (i4[1]), ``numEdges`` (i4[1]) and ``edgeIndex``
	(i4[2,E]), plus the groups ``NODEFEATRS`` and ``EDGEFEATRS`` with one dataset per
	feature, (N,k) or (E,k) in the precision of the graph, and their names, in
	order, in the attribute ``feature_names``.

	Args:
		fname (str): Path of the file.
		num_nodes (int): Number of nodes.
		num_edges (int): Number of edges.
		edge_index (np.ndarray): Edges as (2,E) or (E,2) node indices.
		node_features_dict (dict): Node features, name to array (N,k).
		edge_features_dict (dict): Edge features, name to array (E,k).
		mode (str, optional): Mode to open the file (default: ``'w'``).
	'''

	if node_features_dict is None or edge_features_dict is None:
		raiseError("Both node and edge feature dictionaries are required.")

	# Normalize edge_index shape and dtype -> int32 on disk
	edge_index = np.asarray(edge_index)
	if edge_index.ndim == 2 and edge_index.shape[0] != 2 and edge_index.shape[1] == 2:
		edge_index = edge_index.T  # Ensure shape (2, E)
	edge_index = edge_index.astype('int32', copy=False)

	# Validate that features are numeric, they are saved in their own precision
	node_features_dict = _h5_prep_numeric_features(node_features_dict)
	edge_features_dict = _h5_prep_numeric_features(edge_features_dict)

	f  = h5py.File(fname, mode=mode)
	f.attrs['Version'] = PYLOM_H5_VERSION

	if 'GRAPH' in f:
		raiseError("/GRAPH group already exists. Use a new output file or mode='w'.")
	g = f.create_group('GRAPH')
	g.attrs['schema'] = 'graph_flat_v2'  # Store a str attribute for version validation

	g.create_dataset('numNodes', (1,), dtype='i4', data=int(num_nodes))
	g.create_dataset('numEdges', (1,), dtype='i4', data=int(num_edges))
	g.create_dataset('edgeIndex', data=edge_index, dtype='i4')

	# Node features
	node_grp = g.create_group('NODEFEATRS')
	node_names = list(node_features_dict.keys())
	node_grp.attrs['feature_names'] = np.array(node_names, dtype='S')

	for name in node_names:
		node_grp.create_dataset(name, data=node_features_dict[name])

	# Edge features
	edge_grp = g.create_group('EDGEFEATRS')
	edge_names = list(edge_features_dict.keys())
	edge_grp.attrs['feature_names'] = np.array(edge_names, dtype='S')

	for name in edge_names:
		edge_grp.create_dataset(name, data=edge_features_dict[name])

	f.close()


@cr('io.load_graph_serial')
def h5_load_graph_serial(fname):
	r'''
	Load a graph saved by h5_save_graph_serial.

	Args:
		fname (str): Path of the file.

	Returns:
		tuple: Number of nodes, number of edges, edge index (2,E) as int64, node features and edge features, as ordered dictionaries in the stored order and precision.
	'''
	f  = h5py.File(fname, mode='r')
	if 'GRAPH' not in f:
		raiseError("Missing /GRAPH group in HDF5 file.")
	g = f['GRAPH']

	# Strict schema check
	schema = g.attrs.get('schema', None)
	if schema is None:
		raiseError("Missing /GRAPH.attrs['schema']. Expected 'graph_flat_v2'.")
	if isinstance(schema, (bytes, bytearray)):
		schema = schema.decode('utf8')
	if str(schema) != 'graph_flat_v2':
		raiseError(f"Unsupported graph schema '{schema}'. Expected 'graph_flat_v2'.")

	num_nodes = int(g['numNodes'][0])
	num_edges = int(g['numEdges'][0])

	edge_index = g['edgeIndex'][()]
	# Normalize to (2, E) int64 for in-memory usage
	if edge_index.ndim == 2 and edge_index.shape[0] != 2 and edge_index.shape[1] == 2:
		edge_index = edge_index.T
	edge_index = edge_index.astype('int64', copy=False)

	# Node features in stored order
	if 'NODEFEATRS' not in g:
		raiseError("Missing /GRAPH/NODEFEATRS group.")
	node_grp = g['NODEFEATRS']
	if 'feature_names' not in node_grp.attrs:
		raiseError("Missing feature_names attribute in /GRAPH/NODEFEATRS.")

	node_names = _h5_decode_bytes_list(node_grp.attrs['feature_names'])
	node_features_dict = OrderedDict()
	for name in node_names:
		arr = node_grp[name][()]
		# Enforce numeric, keep the stored precision
		if arr.dtype == np.dtype('O') or arr.dtype.kind in ('U', 'S'):
			raiseError(f"Node feature '{name}' has non-numeric dtype={arr.dtype}.")
		node_features_dict[name] = arr

	# Edge features in stored order
	if 'EDGEFEATRS' not in g:
		raiseError("Missing /GRAPH/EDGEFEATRS group.")
	edge_grp = g['EDGEFEATRS']
	if 'feature_names' not in edge_grp.attrs:
		raiseError("Missing feature_names attribute in /GRAPH/EDGEFEATRS.")

	edge_names = _h5_decode_bytes_list(edge_grp.attrs['feature_names'])
	edge_features_dict = OrderedDict()
	for name in edge_names:
		arr = edge_grp[name][()]
		# Enforce numeric, keep the stored precision
		if arr.dtype == np.dtype('O') or arr.dtype.kind in ('U', 'S'):
			raiseError(f"Edge feature '{name}' has non-numeric dtype={arr.dtype}.")
		edge_features_dict[name] = arr

	f.close()

	return num_nodes, num_edges, edge_index, node_features_dict, edge_features_dict
