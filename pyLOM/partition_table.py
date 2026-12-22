#!/usr/bin/env python
#
# pyLOM, dataset.
#
# Dataset class, reader and reduction routines.
#
# Last rev: 17/12/2026
from __future__ import print_function, division

import numpy as np

from .utils import cr, mem, MPI_SIZE, worksplit, mpi_gather, mpi_multiplicity, mpi_unmask, raiseError


class PartitionTable(object):
	r'''
	Partition of a mesh or dataset over the MPI ranks: the number of cells and
	points of each partition. It can be read with the data or built as a new
	partition.

	Attributes:
		_nparts (int): Number of partitions.
		_ids (np.ndarray): Identifier of each partition, from 1 (nparts,).
		_elements (np.ndarray): Number of cells of each partition (nparts,).
		_points (np.ndarray): Number of points of each partition (nparts,).
		_master (bool): Rank 0 is a master without data; always False in serial.
		_inods (np.ndarray): Points of this partition, set by :meth:`create_partition_points`; None until then.
	'''
	def __init__(self,nparts,ids,elements,points,has_master=False):
		r'''
		Build a partition table.

		Args:
			nparts (int): Number of partitions.
			ids (np.ndarray): Identifier of each partition, from 1 (nparts,).
			elements (np.ndarray): Number of cells of each partition (nparts,).
			points (np.ndarray): Number of points of each partition (nparts,).
			has_master (bool, optional): Rank 0 is a master without data; only used in parallel runs (default: ``False``).
		'''
		self._nparts   = nparts
		self._ids      = ids
		self._elements = elements
		self._master   = has_master if MPI_SIZE > 1 else False
		self._points   = points
		self._inods    = None

	def __str__(self):
		r'''
		Returns:
			str: Table with the identifier and the number of cells and points of each partition.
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
		# The master holds no data
		if self._master and rank == 0 and not MPI_SIZE == 1:
			return 0, 0
		offst    = 1 if not self._master else 0
		mask_idx = self.Ids < rank + offst
		this_idx = self.Ids == rank + offst
		# A rank without a partition would fail here while the others wait in collective calls
		if not np.any(this_idx):
			raiseError(f'Rank <{rank}> has no partition: the partition table has <{self.n_partitions}> partitions{" plus a master" if self._master else ""} and the run has <{MPI_SIZE}> ranks')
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
		conec       = conec.flatten()
		self._inods = np.unique(conec[conec >= 0])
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
		return (ndim*self._inods[:,None] + np.arange(ndim,dtype=self._inods.dtype)).ravel()

	@cr('PartTable.reorder')
	def reorder_points(self,xyz,connectivity):
		r'''
		Reorder the points to follow the partition table, in serial.

		The output holds the nodes of the cells of each partition, partition after
		partition. A node shared by several partitions appears once in each of them,
		so the output can have more points than the input.

		Args:
			xyz (np.ndarray): Point coordinates (npoints,ndim).
			connectivity (np.ndarray): Connectivity of all the cells, partition after partition; -1 pads cells with fewer nodes.

		Returns:
			np.ndarray: Reordered coordinates.
		'''
		mynods = []
		# Loop all the partitions, their elements are consecutive in the connectivity
		for ipart in range(self.n_partitions):
			istart = int(np.sum(self.Elements[:ipart]))
			iend   = istart + int(self.Elements[ipart])
			conec  = connectivity[istart:iend].flatten()
			# Negative entries pad the elements with fewer nodes
			mynods.append(np.unique(conec[conec >= 0]))
		# Return
		return xyz[np.concatenate(mynods)]

	def update_points(self,npoints_new):
		r'''
		Update the number of points of every partition.

		Args:
			npoints_new (int): New number of points of this rank; gathered from all the ranks.
		'''
		p = mpi_gather(npoints_new,all=True)
		p = p if isinstance(p,np.ndarray) else np.array([p],np.int32)
		# The master is not one of the partitions
		self._points = p[1:] if self._master else p

	def check_split(self):
		r'''
		Whether the table has one partition per rank (plus the master, if any).

		Returns:
			bool: True if the data can be read with the stored partition.
		'''
		# Deal with master and serial
		offst = 1 if self._master and not MPI_SIZE == 1 else 0
		return self._nparts + offst == MPI_SIZE

	@cr('PartTable.shared_points')
	def shared_points(self,order,ndim=1):
		r'''
		Weights and owned rows of point data whose points can be repeated on several ranks.

		Data on the points of a mesh repeats the points on the boundaries between
		partitions on every rank that holds them (finite element convention), so sums over
		the ranks count them more than once. A point held by k ranks gets the weight 1/k on
		each of them, and is owned by the lowest one. Passing the weights as W to the
		reduced order models, or keeping only the owned rows, counts every point once.
		Collective: every rank must call it.

		Args:
			order (np.ndarray): Global index of each local point (npoints,).
			ndim (int, optional): Rows per point; the rows of point p are ndim*p, ..., ndim*p + ndim - 1 (default: ``1``).

		Returns:
			tuple[np.ndarray, np.ndarray]: Weight 1/k of each local row (npoints*ndim,), and whether this rank owns it (npoints*ndim,).
		'''
		k, owned = mpi_multiplicity(order)
		return np.repeat(1./k,ndim), np.repeat(owned,ndim)

	@cr('PartTable.unmask_points')
	def unmask_points(self,values,order,ndim=1):
		r'''
		Rows of all the local points from the rows of the owned points: the inverse of keeping the owned rows.

		Each repeated point gets the rows of the rank that owns it (see shared_points).
		Collective: every rank must call it.

		Args:
			values (np.ndarray): Rows of the owned points, in local order (nowned*ndim,...).
			order (np.ndarray): Global index of each local point (npoints,).
			ndim (int, optional): Rows per point (default: ``1``).

		Returns:
			np.ndarray: Rows of all the local points (npoints*ndim,...).
		'''
		k, owned = mpi_multiplicity(order)
		# The ndim rows of a point are consecutive: move them as one row per point
		vals = values.reshape((values.shape[0]//ndim,ndim)+values.shape[1:])
		return mpi_unmask(vals,order,owned,nranks=k).reshape((owned.shape[0]*ndim,)+values.shape[1:])

	@classmethod
	@cr('PartTable.new')
	def new(cls,nparts,nelems,npoints,has_master=False):
		r'''
		New partition table that splits the cells and points evenly, in serial.

		Args:
			nparts (int): Number of partitions.
			nelems (int): Total number of cells.
			npoints (int): Total number of points.
			has_master (bool, optional): Rank 0 is a master without data (default: ``False``).

		Returns:
			PartitionTable: The new table.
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
		r'''
		Partition table from a pyQvarsi partition table.

		Args:
			ptable (pyQvarsi.PartitionTable): Table to convert.
			porder (int, optional): Polynomial order of the elements; each one becomes porder**ndime linear cells (default: ``1``).
			ndime (int, optional): Number of dimensions of the elements (default: ``3``).
			has_master (bool, optional): Rank 0 is a master without data (default: ``False``).

		Returns:
			PartitionTable: The new table.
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
