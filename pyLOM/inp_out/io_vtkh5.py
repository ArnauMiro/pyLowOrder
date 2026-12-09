#!/usr/bin/env python
#
# VTKH5 Input Output
#
# Last rev: 28/10/2022
from __future__ import print_function, division

import numpy as np, h5py

from ..utils import cr, MPI_RANK, MPI_SIZE, MPI_COMM, mpi_reduce, mpi_bcast, mpi_gather

VTKTYPE = np.bytes_('UnstructuredGrid')
VTKVERS = np.array([1,0],np.int32)


def _vtkh5_create_structure(file):
	'''
	Create the basic structure of a VTKH5 file.

	Args:
		file (h5py.File).

	Returns:
		[h5py.Group, h5py.Group, h5py.Group, h5py.Group]:
			Main, cell data, point data and field data groups.
	'''
	# Create main group
	main = file.create_group('VTKHDF')
	main.attrs['Type']    = VTKTYPE
	main.attrs['Version'] = VTKVERS
	# Create cell data group
	cdata = main.create_group('CellData')
	pdata = main.create_group('PointData')
	fdata = main.create_group('FieldData')
	# Return created groups
	return main, cdata, pdata, fdata

def _vtkh5_connectivity_and_offsets(lnods):
	'''
	Build the offsets array (starting point per each element).

	Args:
		lnods (np.ndarray) : List of nodes.

	Returns:
		[np.ndarray, np.ndarray]:
			Flattened list of nodes and offset array.
	'''
	# Compute the number of points per cell
	ppcell = np.sum(lnods >= 0,axis=1)
	# Flatten the connectivity array, dropping the -1 that pad the cells
	# with fewer nodes in a mixed mesh (they are not point ids)
	lnodsf = lnods.flatten('c')
	lnodsf = lnodsf[lnodsf >= 0]
	# Now build the offsets vector
	offset = np.zeros((ppcell.shape[0]+1,),np.int32)
	offset[1:] = np.cumsum(ppcell)
	return lnodsf, offset

def _vtkh5_write_mesh_serial(file,xyz,lnods,ltype):
	'''
	Write the mesh and the connectivity to the VTKH5 file. Serial version.

	Args:
		file (h5py.File).
		xyz (np.ndarray) : Coordinates array.
		lnods (np.ndarray) : List of nodes.
		ltype (np.ndarray) : List of types.

	Returns:
		[int, int]:
			Number of points, number of cells.
	'''
	# Create dataset for number of points
	npoints, ndim = xyz.shape
	file.create_dataset('NumberOfPoints',(1,),dtype=int,data=npoints)
	file.create_dataset('Points',(npoints,ndim),dtype=xyz.dtype,data=xyz)
	# Create dataset for number of cells
	lnods, offsets = _vtkh5_connectivity_and_offsets(lnods)
	ncells = ltype.shape[0]
	ncsize = lnods.shape[0]
	file.create_dataset('NumberOfCells',(1,),dtype=int,data=ncells)
	file.create_dataset('NumberOfConnectivityIds',(1,),dtype=int,data=ncsize)
	file.create_dataset('Connectivity',(ncsize,),dtype=int,data=lnods)
	file.create_dataset('Offsets',(ncells+1,),dtype=int,data=offsets)
	file.create_dataset('Types',(ncells,),dtype=np.uint8,data=ltype)
	# Return some parameters
	return npoints, ncells 

def _vtkh5_write_mesh_mpio(file,xyz,lnods,ltype, ptable):
	'''
	Write the mesh and the connectivity to the VTKH5 file. Parallel version.

	Args:
		file (h5py.File).
		xyz (np.ndarray) : Coordinates array.
		lnods (np.ndarray) : List of nodes.
		ltype (np.ndarray) : List of types.
		ptable (PartitionTable).

	Returns:
		[int, int]:
			Number of points, number of cells.
	'''
	myrank, nparts  = MPI_RANK, MPI_SIZE
	# Create datasets for point data
	npoints      = xyz.shape[0]                               # Number of points of this partition
	npG          = int(mpi_reduce(npoints,op='sum',all=True)) # Total number of points
	npoints_dset = file.create_dataset('NumberOfPoints',(nparts,),dtype=int)
	points_dset  = file.create_dataset('Points',(npG,3),dtype=xyz.dtype)
	# Create datasets for cell data
	ncells          = ltype.shape[0]
	lnods, offsets  = _vtkh5_connectivity_and_offsets(lnods)
	ncsize      = lnods.shape[0] # point ids of this partition, without the padding
	ncG, nsG    = int(mpi_reduce(ncells,op='sum',all=True)), int(mpi_reduce(ncsize,op='sum',all=True))
	ncells_dset = file.create_dataset('NumberOfCells',(nparts,),dtype=int)
	nids_dset   = file.create_dataset('NumberOfConnectivityIds',(nparts,),dtype=int)
	conec_dset  = file.create_dataset('Connectivity',(nsG,),dtype=int)
	offst_dset  = file.create_dataset('Offsets',(ncG+nparts,),dtype=int)
	types_dset  = file.create_dataset('Types',(ncG,),dtype=np.uint8)
	# Each partition writes its own part
	# Point data
	istart, iend = ptable.partition_bounds(myrank,points=True)
	npoints_dset[myrank]       = npoints
	points_dset[istart:iend,:] = xyz
	# Cell data
	istart, iend = ptable.partition_bounds(myrank,points=False)
	ncells_dset[myrank] = ncells
	nids_dset[myrank]   = ncsize
	offst_dset[istart+myrank:iend+(myrank+1)] = offsets
	types_dset[istart:iend] = ltype
	# Connectivity: the cells may have different sizes, so each partition starts
	# after the point ids of the partitions before it
	sizes  = mpi_gather(ncsize,all=True)
	istart = int(np.sum(sizes[:myrank]))
	conec_dset[istart:istart+ncsize] = lnods
	# Return some parameters
	return npG, ncG

def _vtkh5_link_mesh(file,lname):
	'''
	Create external link mesh to the VTKH5 file.

	Args:
		file (h5py.File).
		lname (str) : Name of the external link.
	'''
	file['NumberOfPoints']          = h5py.ExternalLink(lname,'VTKHDF/NumberOfPoints')
	file['NumberOfCells']           = h5py.ExternalLink(lname,'VTKHDF/NumberOfCells')
	file['NumberOfConnectivityIds'] = h5py.ExternalLink(lname,'VTKHDF/NumberOfConnectivityIds')
	file['Points']                  = h5py.ExternalLink(lname,'VTKHDF/Points')
	file['Connectivity']            = h5py.ExternalLink(lname,'VTKHDF/Connectivity')
	file['Offsets']                 = h5py.ExternalLink(lname,'VTKHDF/Offsets')
	file['Types']                   = h5py.ExternalLink(lname,'VTKHDF/Types')


@cr('vtkh5IO.save_mesh')
def vtkh5_save_mesh(fname,mesh,ptable,mpio=True,mode='w'):
<<<<<<< HEAD
	'''
	Save the mesh component into a VTKH5 file.

	Args:
		fname (str): File name.
		mesh (Mesh).
		ptable (PartitionTable).
		mpio (bool, optional) : ``True`` (default) for save in parallel and
			``False`` for the serial
		mode (str, optional) : ``'w'`` (default) for overwrite and
			``'a'`` for append.
=======
	r'''
	Save a mesh to a VTKHDF file, in serial or in parallel.

	Args:
		fname (str): Path of the file.
		mesh (Mesh): Mesh to save.
		ptable (PartitionTable): Partition table of the mesh.
		mpio (bool, optional): Use parallel IO when running on several ranks (default: ``True``).
		mode (str, optional): Mode to open the file (default: ``'w'``).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	if mpio and not MPI_SIZE == 1:
		vtkh5_save_mesh_mpio(fname,mode,mesh.xyz,mesh.connectivity,mesh.eltype2VTK,ptable)
	else:
		vtkh5_save_mesh_serial(fname,mode,mesh.xyz,mesh.connectivity,mesh.eltype2VTK)

def vtkh5_save_mesh_serial(fname,mode,xyz,lnods,ltype):
<<<<<<< HEAD
	'''
	Save the mesh component into a VTKH5 file. Serial version.

	Args:
		fname (str): File name.
		mode (str, optional) : ``'w'`` (default) for overwrite and
			``'a'`` for append.
		xyz (np.ndarray) : Coordinates array.
		lnods (np.ndarray) : List of nodes.
		ltype (np.ndarray) : List of types.
=======
	r'''
	Save a mesh to a VTKHDF file in serial.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		xyz (np.ndarray): Point coordinates (npoints,ndim).
		lnods (np.ndarray): Connectivity (ncells,nnodcell); -1 pads cells with fewer nodes.
		ltype (np.ndarray): VTK cell type of each cell (ncells,).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	# Open file for writing
	file = h5py.File(fname,mode)
	# Create the file structure
	main, _, _, _ = _vtkh5_create_structure(file)
	# Write the mesh
	_vtkh5_write_mesh_serial(main,xyz,lnods,ltype)
	# Close file
	file.close()

def vtkh5_save_mesh_mpio(fname,mode,xyz,lnods,ltype,ptable):
<<<<<<< HEAD
	'''
	Save the mesh component into a VTKH5 file. Parallel version.

	Args:
		fname (str): File name.
		mode (str, optional) : ``'w'`` (default) for overwrite and
			``'a'`` for append.
		xyz (np.ndarray) : Coordinates array.
		lnods (np.ndarray) : List of nodes.
		ltype (np.ndarray) : List of types.
=======
	r'''
	Save a mesh to a VTKHDF file in parallel, one VTK partition per rank.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		xyz (np.ndarray): Local point coordinates (npoints,3).
		lnods (np.ndarray): Local connectivity (ncells,nnodcell); -1 pads cells with fewer nodes.
		ltype (np.ndarray): VTK cell type of each local cell (ncells,).
		ptable (PartitionTable): Partition table of the mesh.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	# Open file for writing
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM)
	# Create the file structure
	main, _, _, _ = _vtkh5_create_structure(file)
	# Write the mesh
	_vtkh5_write_mesh_mpio(main,xyz,lnods,ltype,ptable)
	# Close file
	file.close()


@cr('vtkh5IO.link_mesh')
def vtkh5_link_mesh(fname,lname,mpio=True,mode='w'):
<<<<<<< HEAD
	'''
	Link the mesh component into a VTKH5 file.

	Args:
		fname (str): File name.
		lname (str): Link name.
		mpio (bool, optional) : ``True`` (default) for save in parallel and
			``False`` for the serial
		mode (str, optional) : ``'w'`` (default) for overwrite and
			``'a'`` for append.
=======
	r'''
	Create a VTKHDF file that links the mesh stored in another file.

	Args:
		fname (str): Path of the new file.
		lname (str): Path of the mesh file, relative to the new file.
		mpio (bool, optional): Use parallel IO when running on several ranks (default: ``True``).
		mode (str, optional): Mode to open the file (default: ``'w'``).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	if mpio and not MPI_SIZE == 1:
		vtkh5_link_mesh_mpio(fname,mode,lname)
	else:
		vtkh5_link_mesh_serial(fname,mode,lname)

def vtkh5_link_mesh_serial(fname,mode,lname):
<<<<<<< HEAD
	'''
	Save the mesh component into a VTKH5 file. Serial version.

	Args:
		fname (str): File name.
		mode (str) : ``'w'`` for overwrite and ``'a'`` for append.
		lname (str): Link name.
=======
	r'''
	Create a VTKHDF file that links the mesh stored in another file, in serial.

	Args:
		fname (str): Path of the new file.
		mode (str): Mode to open the file.
		lname (str): Path of the mesh file, relative to the new file.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	# Open file for writing
	file = h5py.File(fname,mode)
	# Create the file structure
	main, _, _, _ = _vtkh5_create_structure(file)
	# Link the mesh
	_vtkh5_link_mesh(main,lname)
	# Close file
	file.close()

def vtkh5_link_mesh_mpio(fname,mode,lname):
<<<<<<< HEAD
	'''
	Save the mesh component into a VTKH5 file. Parallel version.

	Args:
		fname (str): File name.
		mode (str) : ``'w'`` for overwrite and ``'a'`` for append.
		lname (str): Link name.
=======
	r'''
	Create a VTKHDF file that links the mesh stored in another file, in parallel.

	Args:
		fname (str): Path of the new file.
		mode (str): Mode to open the file.
		lname (str): Path of the mesh file, relative to the new file.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	# Open file for writing
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM)
	# Create the file structure
	main, _, _, _ = _vtkh5_create_structure(file)
	# Link the mesh
	_vtkh5_link_mesh(main,lname)
	# Close file
	file.close()


@cr('vtkh5IO.save_field')
def vtkh5_save_field(fname,instant,time,point,varDict,ptable,mpio=True,mode='a'):
<<<<<<< HEAD
	'''
	Save the mesh component into a VTKH5 file.

	Args:
		fname (str): File name.
		instant (int) : Instant saved, i.e. index of the time step.
		time (float) : Physical time for the given instant.
		point (bool) : Indicates if the data is given at the points in contrast
			to the case where it is given at the cells.
		varDict (dict) : Dictionary of variables.
		ptable (PartitionTable).
		mpio (bool, optional) : ``True`` (default) for save in parallel and
			``False`` for the serial
		mode (str, optional) : ``'w'`` (default) for overwrite and
			``'a'`` for append.
=======
	r'''
	Write fields of one instant in a VTKHDF file, in serial or in parallel.

	Args:
		fname (str): Path of the file, which must already hold or link the mesh.
		instant (int): Index of the instant.
		time (float): Time of the instant.
		point (bool): Whether the data is on points (True) or cells (False).
		varDict (dict): Fields, name to local array (n,) or (n,ndim).
		ptable (PartitionTable): Partition table of the data.
		mpio (bool, optional): Use parallel IO when running on several ranks (default: ``True``).
		mode (str, optional): Mode to open the file (default: ``'a'``).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	if mpio and not MPI_SIZE == 1:
		vtkh5_save_field_mpio(fname,mode,instant,time,point,varDict,ptable)
	else:
		vtkh5_save_field_serial(fname,mode,instant,time,point,varDict)

def vtkh5_save_field_serial(fname,mode,instant,time,point,varDict):
<<<<<<< HEAD
	'''
	Save the mesh component into a VTKH5 file. Serial version.

	Args:
		fname (str): File name.
		mode (str) : ``'w'`` for overwrite and ``'a'`` for append.
		instant (int) : Instant saved, i.e. index of the time step.
		time (float) : Physical time for the given instant.
		point (bool) : Indicates if the data is given at the points in contrast
			to the case where it is given at the cells.
		varDict (dict) : Dictionary of variables.
=======
	r'''
	Write fields of one instant in a VTKHDF file in serial.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		instant (int): Index of the instant.
		time (float): Time of the instant.
		point (bool): Whether the data is on points (True) or cells (False).
		varDict (dict): Fields, name to array (n,) or (n,ndim).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	# Open file for writing (append to a mesh)
	file = h5py.File(fname,mode)
	main = file['VTKHDF']
	# Write dt and instant as field data
	main['FieldData'].create_dataset('InstantValue',(1,),dtype=int,data=instant)
	main['FieldData'].create_dataset('TimeValue',(1,),dtype=float,data=time)
	# Write the variables
	for var in varDict.keys():
		# Obtain in which group to write
		group = 'PointData' if point else 'CellData'
		# Create and write
		main[group].create_dataset(var,varDict[var].shape,dtype=varDict[var].dtype,data=varDict[var])
	# Close file
	file.close()

def vtkh5_save_field_mpio(fname,mode,instant,time,point,varDict,ptable):
<<<<<<< HEAD
	'''
	Save the mesh component into a VTKH5 file. Parallel version.

	Args:
		fname (str): File name.
		mode (str) : ``'w'`` for overwrite and ``'a'`` for append.
		instant (int) : Instant saved, i.e. index of the time step.
		time (float) : Physical time for the given instant.
		point (bool) : Indicates if the data is given at the points in contrast
			to the case where it is given at the cells.
		varDict (dict) : Dictionary of variables.
		ptable (PartitionTable).
=======
	r'''
	Write fields of one instant in a VTKHDF file in parallel.

	Args:
		fname (str): Path of the file.
		mode (str): Mode to open the file.
		instant (int): Index of the instant.
		time (float): Time of the instant.
		point (bool): Whether the data is on points (True) or cells (False).
		varDict (dict): Fields, name to local array (n,) or (n,ndim).
		ptable (PartitionTable): Partition table of the data.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	myrank = MPI_RANK
	# Open file for writing
	file = h5py.File(fname,mode,driver='mpio',comm=MPI_COMM)
	main = file['VTKHDF']
	# Write dt and instant as field data
	main['FieldData'].create_dataset('InstantValue',(1,),dtype=int,data=instant)
	main['FieldData'].create_dataset('TimeValue',(1,),dtype=float,data=time)
	# Create the dictionaries
	dsets = {}
	for var in varDict.keys():
		group   = mpi_bcast('PointData' if point else 'CellData',root=1)
		npG     = int(mpi_reduce(varDict[var].shape[0],op='sum',all=True)) # Total number of points
		nsizeG  = int(mpi_reduce(varDict[var].shape[1] if len(varDict[var].shape) > 1 else 0,op='max',all=True))
		dsets[var] = main[group].create_dataset(var,(npG,) if nsizeG == 0 else (npG,nsizeG) if nsizeG > 0 else (npG,),dtype=varDict[var].dtype)
	# Write the variables
	for var in varDict.keys():
		istart, iend = ptable.partition_bounds(myrank,points=point)
		if len(varDict[var].shape) == 1: # Scalar field
			dsets[var][istart:iend] = varDict[var]
		else: # Vectorial or tensorial field
			dsets[var][istart:iend,:] = varDict[var]
	# Close file
	file.close()
