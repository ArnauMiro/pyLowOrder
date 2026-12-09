#!/usr/bin/env python
#
# pyLOM, dataset.
#
# Dataset class, reader and reduction routines.
#
# Last rev: 30/07/2021
from __future__ import print_function, division

import numpy as np

from .utils import cr, mem, MPI_SIZE, worksplit, mpi_gather


class PartitionTable(object):
	'''
	The partition table class contains information on the 
	partition used for the given dataset or  it can generate
	a new partition.

	Attributes:
		_nparts (int): Number of partitions.
		_ids (np.ndarray): Array of Id of all partitions.
		_elements (np.ndarray): Array of the number of elements of each partition.
		_master (bool): Treat rank zero as master rank.
		_points (np.ndarray): Array of the number of points of of each partition.
		_inods (np.ndarray) : Array of points of the current partition.
	'''
	def __init__(self,nparts,ids,elements,points,has_master=False):
<<<<<<< HEAD
		'''
		Class constructor.

		Args:
			nparts (int): Number of partitions.
			ids (np.ndarray): Array of Id of all partitions.
			elements (np.ndarray): Array of the number of elements of each partition.
			points (np.ndarray): Array of the number of points of of each partition.
			has_master (bool, optional): Treat rank zero as master rank. Default is ``False``.
=======
		r'''
		Build a partition table.

		Args:
			nparts (int): Number of partitions.
			ids (np.ndarray): Identifier of each partition, from 1 (nparts,).
			elements (np.ndarray): Number of cells of each partition (nparts,).
			points (np.ndarray): Number of points of each partition (nparts,).
			has_master (bool, optional): Rank 0 is a master without data; only used in parallel runs (default: ``False``).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		self._nparts   = nparts
		self._ids      = ids
		self._elements = elements
		self._master   = has_master if MPI_SIZE > 1 else False
		self._points   = points
		self._inods    = None

	def __str__(self):
		'''
		Returns:
			str:
				Brief description.
		'''
		out  = 'Partition Table:\nnumber of partitions: %d\n' % self.n_partitions
		out += '\tIds  |  Elements  |  Points  \n'
		for ipart in range(self.n_partitions):
			out += '\t %03d |    %04d    |    %04d \n' %(self.Ids[ipart],self.Elements[ipart],self.Points[ipart])
		return out

	@cr('PartTable.pbounds')
	def partition_bounds(self,rank,ndim=1,points=True):
		r'''
		First and last (excluded) global rows of a rank.

		Args:
			rank (int): MPI rank.
			ndim (int, optional): Rows per point or cell, for fields with several components (default: ``1``).
			points (bool, optional): Use the points (True) or the cells (False) (default: ``True``).

		Returns:
			tuple[int, int]: Start and end rows.
		'''
<<<<<<< HEAD
		Compute the partition bounds for a given rank.
		
		Args:
			rank (int) : Current MPI_RANK.
			ndim (int, optional) : Dimension of the variable. Default is 1.
			points (bool, optional) : ``True`` (as default) for treating the variable as data at the
				nodes, ``False`` as data at the elements.

		Returns:
			[int, int] : Start and end indices of the global vatiable array.
		'''
		if self._master and rank == 0 and not MPI_SIZE == 1: 
			return 0, 1
=======
		# The master holds no data
		if self._master and rank == 0 and not MPI_SIZE == 1:
			return 0, 0
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		offst    = 1 if not self._master else 0
		mask_idx = self.Ids < rank + offst
		this_idx = self.Ids == rank + offst
		table    = self.Points if points else self.Elements
		istart   = np.sum(table[mask_idx])*ndim
		iend     = istart + table[this_idx][0]*ndim
		return istart, iend

	@cr('PartTable.set_ppoints')
	def create_partition_points(self,conec):
		r'''
		Find the points of this partition from its connectivity and update the point counts.

		Args:
			conec (np.ndarray): Connectivity of the local cells, with global point indices; -1 pads cells with fewer nodes.
		'''
<<<<<<< HEAD
		Find which nodes this partition has.

		Args:
			conec (np.ndarray) : The conncectivity matrix.
		'''
		self._inods = np.unique(conec.flatten())
=======
		conec       = conec.flatten()
		self._inods = np.unique(conec[conec >= 0])
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		self.update_points(self._inods.shape[0])

	@cr('PartTable.ppoints')
	def partition_points(self,ndim=1):
		r'''
		Global rows of the points of this partition, as found by create_partition_points.

		Args:
			ndim (int, optional): Rows per point; the rows of point p are ndim*p, ..., ndim*p + ndim - 1 (default: ``1``).

		Returns:
			np.ndarray: Global rows (npoints*ndim,).
		'''
<<<<<<< HEAD
		Compute the points to be read for this partition.

		Args:
			npoints (int) : Number of points.
			ndim (int, optional) : Number of dimensions of the variable to read. Default is 1.

		Returns:
			np.ndarray : Nodes to be read for this partition.
		'''
		mynods  = np.array([],np.int32)
		# Deal with multiple dimensions
		for idim in range(ndim):
			mynods = np.hstack((mynods,self._inods+idim*npoints))
		return mynods		

	@cr('PartTable.reorder')
	def reorder_points(self,xyz,connectivity):
		'''
		Reorder the points array so that in matches with
		the partition table, in serial algorithm.

		Args:
			xyz (np.ndarray) : Points to reorder.
			connectivity (np.ndarray) : Connectivity array.

		Returns:
			np.ndarray : Reordered points.
		'''
		xyz_new = np.zeros_like(xyz)
		# Loop all the partitions
		for ipart in range(self.n_partitions):
			mynods = self.partition_points(ipart,connectivity)
			# Rearrange the node vector
			nstart  = np.cumsum(self.Points[:ipart])
			nend    = self.Points[ipart] + nstart
			xyz_new[nstart:nend] = xyz[mynods]
=======
		return (ndim*self._inods[:,None] + np.arange(ndim,dtype=self._inods.dtype)).ravel()

	@cr('PartTable.reorder')
	def reorder_points(self,xyz,conectivity):
		r'''
		Reorder the points to follow the partition table, in serial.

		The output holds the nodes of the cells of each partition, partition after
		partition. A node shared by several partitions appears once in each of them,
		so the output can have more points than the input.

		Args:
			xyz (np.ndarray): Point coordinates (npoints,ndim).
			conectivity (np.ndarray): Connectivity of all the cells, partition after partition; -1 pads cells with fewer nodes.

		Returns:
			np.ndarray: Reordered coordinates.
		'''
		mynods = []
		# Loop all the partitions, their elements are consecutive in the connectivity
		for ipart in range(self.n_partitions):
			istart = int(np.sum(self.Elements[:ipart]))
			iend   = istart + int(self.Elements[ipart])
			conec  = conectivity[istart:iend].flatten()
			# Negative entries pad the elements with fewer nodes
			mynods.append(np.unique(conec[conec >= 0]))
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		# Return
		return xyz[np.concatenate(mynods)]

	def update_points(self,npoints_new):
<<<<<<< HEAD
		'''
		Update the number of points on the table.

		Args:
			n_points_new (np.ndarray) : New array of points
=======
		r'''
		Update the number of points of every partition.

		Args:
			npoints_new (int): New number of points of this rank; gathered from all the ranks.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		p = mpi_gather(npoints_new,all=True)
		p = p if isinstance(p,np.ndarray) else np.array([p],np.int32)
		# The master is not one of the partitions
		self._points = p[1:] if self._master else p

	def check_split(self):
<<<<<<< HEAD
		'''
		See if a table has the same number of subdomains
		than the number of mpi ranks.

		Returns:
			bool : The result of the check.
=======
		r'''
		Whether the table has one partition per rank (plus the master, if any).

		Returns:
			bool: True if the data can be read with the stored partition.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		# Deal with master and serial
		offst = 1 if self._master and not MPI_SIZE == 1 else 0
		return self._nparts + offst == MPI_SIZE

	@classmethod
	@cr('PartTable.new')
	def new(cls,nparts,nelems,npoints,has_master=False):
<<<<<<< HEAD
		'''
		Create a new partition table, in serial algorithm.

		Attributes:
			nparts (int): Number of partitions.
			elements (np.ndarray): Array of the number of elements of each partition.
			npoints (np.ndarray): Array of the number of points of of each partition.
			has_master (bool, optional): Treat rank zero as master rank. Default is ``False``.

		Returns:
			PartitionTable : The created table.
=======
		r'''
		New partition table that splits the cells and points evenly, in serial.

		Args:
			nparts (int): Number of partitions.
			nelems (int): Total number of cells.
			npoints (int): Total number of points.
			has_master (bool, optional): Rank 0 is a master without data (default: ``False``).

		Returns:
			PartitionTable: The new table.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		ids      = np.zeros((nparts,),np.int32)
		points   = np.zeros((nparts,),np.int32)
		elements = np.zeros((nparts,),np.int32)
		# For all the partitions do
		for ipart in range(nparts):
			ids[ipart] = ipart + 1
			# Split the number of elements
			istart, iend = worksplit(0,nelems,ipart,nWorkers=nparts)
			# How many elements do I have
			elements[ipart] = iend - istart
			# How many nodes do I have
			istart, iend  = worksplit(0,npoints,ipart,nWorkers=nparts)
			points[ipart] = iend - istart
		return cls(nparts,ids,elements,points,has_master=has_master)

	@classmethod
	@cr('PartTable.from_pyQvarsi')
	def from_pyQvarsi(cls,ptable,porder=1,ndime=3,has_master=False):
<<<<<<< HEAD
		'''
		Create a partition table from a partition table coming
		from pyQvarsi.

		Args:
			ptable (PartitionTable) : Partition table from pyQvarsi.
			porder (int, optional) : Order of the underlying FEM space. Default is ``1``.
			ndime (int, optional) : Number of dimensions of the domain. Default is ``3``.
			has_master (bool, optional): Treat rank zero as master rank. Default is ``False``.
=======
		r'''
		Partition table from a pyQvarsi partition table.

		Args:
			ptable (pyQvarsi.PartitionTable): Table to convert.
			porder (int, optional): Polynomial order of the elements; each one becomes porder**ndime linear cells (default: ``1``).
			ndime (int, optional): Number of dimensions of the elements (default: ``3``).
			has_master (bool, optional): Rank 0 is a master without data (default: ``False``).

		Returns:
			PartitionTable: The new table.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		nparts   = ptable.n_partitions
		ids      = np.arange(1,nparts+1,dtype=np.int32)
		points   = ptable.Points
		elements = ptable.Elements*porder**ndime
		return cls(nparts,ids,elements,points,has_master=has_master)		

	@property
	def n_partitions(self):
		r'''int: Number of partitions.'''
		return self._nparts
	@property
	def Ids(self):
		r'''np.ndarray: Identifier of each partition, from 1.'''
		return self._ids
	@property
	def Elements(self):
		r'''np.ndarray: Number of cells of each partition.'''
		return self._elements
	@property
	def Points(self):
		r'''np.ndarray: Number of points of each partition.'''
		return self._points
	@property
	def has_master(self):
		r'''bool: Whether rank 0 is a master without data.'''
		return self._master
	@property
	def nodes(self):
		r'''np.ndarray: Global indices of the points of this partition, or None if not computed.'''
		return self._inods
	@nodes.setter
	def nodes(self,inods):
		self._inods = inods
