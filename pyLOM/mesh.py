#!/usr/bin/env python
#
# pyLOM, mesh.
#
# Mesh class, to organize data.
#
# Last rev: 17/12/2026
from __future__ import print_function, division

import os, numpy as np
from collections import defaultdict

from .                import inp_out as io
from .partition_table import PartitionTable
from .vmmath          import cellCenters, normals, cell_adjacency, edge_to_cells, mesh_wall_normals
from .utils           import cr_nvtx as cr, mem, raiseError, mpi_reduce



ALYA2ELTYP = {
	# Linear cells
	-1 :  0, # Empty cell
	 3 :  1, # Line element
	10 :  2, # Triangular cell
	12 :  3, # Quadrangular cell
	30 :  4, # Tetrahedral cell
	37 :  5, # Hexahedron
	34 :  6, # Linear prism
	32 :  7, # Pyramid
	# Quadratic, isoparametric cells
	39 : 15, # HEX27
	# Lagrangian cells
	40 : 25, # HEX64
}

ELTYPE2VTK = {
	 0 : 0,  # Empty cell
	 2 : 5,  # Triangular cell
	 3 : 9,  # Quadrangular cell
	 4 : 10, # Tetrahedral cell
	 6 : 13, # Linear prism
	 7 : 14, # Pyramid
	 5 : 12, # Hexahedron
	25 : 72, # Lagrangian Hexahedron
}

ELTYPE2ENSI = {
	2 : 'tria3',  # Triangular cell
	3 : 'quad4',  # Quadrangular cell
	4 : 'tetra4', # Tetrahedral cell
	6 : 'penta6', # Linear prism
	5 : 'hexa8',  # Hexahedron
}

MTYPE2ID = {
	'STRUCT2D' : 1,
	'STRUCT3D' : 2,
	'UNSTRUCT' : 3,
}

ID2MTYPE = {
	1 : 'STRUCT2D',
	2 : 'STRUCT3D',
	3 : 'UNSTRUCT',
}

class Mesh(object):
	r'''
	Mesh of the case, split over the MPI ranks: points, cells and their global order.

	The cell centers, normals, wall normals and cell connectivity are computed
	the first time they are requested.

	Attributes:
		_type (str): Mesh type, ``'STRUCT2D'``, ``'STRUCT3D'`` or ``'UNSTRUCT'``.
		_xyz (np.ndarray): Local point coordinates (npoints,ndim).
		_xyzc (np.ndarray): Cell centers (ncells,ndim); None until requested.
		_normal (np.ndarray): Cell normals; None until requested.
		_wall_normal (np.ndarray): Wall normals of the cells; None until requested.
		_conec (np.ndarray): Local connectivity (ncells,nnodcell); -1 pads cells with fewer nodes.
		_cell_conec (np.ndarray): Neighbors of each cell; None until requested.
		_eltype (np.ndarray): Element type of each cell (ncells,).
		_cellO (np.ndarray): Global index of each local cell (ncells,).
		_pointO (np.ndarray): Global index of each local point (npoints,).
		_ptable (PartitionTable): Partition table of the mesh.
	'''
	def __init__(self,mtype,xyz,connectivity,eltype,cellOrder,pointOrder,ptable):
		r'''
		Build a mesh from its points and cells.

		Args:
			mtype (str): Mesh type, ``'STRUCT2D'``, ``'STRUCT3D'`` or ``'UNSTRUCT'``.
			xyz (np.ndarray): Local point coordinates (npoints,ndim).
			connectivity (np.ndarray): Local connectivity (ncells,nnodcell), with local point indices; -1 pads cells with fewer nodes.
			eltype (np.ndarray): Element type of each cell (ncells,): 2 triangle, 3 quadrangle, 4 tetrahedron, 5 hexahedron, 6 prism, 7 pyramid.
			cellOrder (np.ndarray): Global index of each local cell (ncells,).
			pointOrder (np.ndarray): Global index of each local point (npoints,).
			ptable (PartitionTable): Partition table of the mesh.
		'''
		self._type   = mtype
		self._xyz    = xyz
		self._xyzc   = None
		self._normal = None
		self._wall_normal = None
		self._conec  = connectivity
		self._cell_conec = None
		self._eltype = eltype
		self._cellO  = cellOrder
		self._pointO = pointOrder
		self._ptable = ptable

	def __str__(self):
		r'''
		Returns:
			str: Summary of the mesh: type, number of points and cells and coordinate bounds.
		'''
		s   = 'Mesh (%s) of %d nodes and %d elements:\n' % (self.type,self.npoints,self.ncells)
		s  += '  > xyz  - max = ' + str(np.nanmax(self._xyz,axis=0)) + ', min = ' + str(np.nanmin(self._xyz,axis=0)) + '\n' \
				if self.npoints > 0 else '  > xyz  - empty!\n'
		return s

	def find_point(self,xyz:np.array):
		r'''
		Local indices of the points with given coordinates.

		Args:
			xyz (np.ndarray): Coordinates to look for (ndim,).

		Returns:
			np.ndarray: Indices of the points with exactly these coordinates.
		'''
		return np.where(np.all(self._xyz == xyz,axis=1))[0]

	def find_cell(self,eltype:int):
		r'''
		Local indices of the cells of a given element type.

		Args:
			eltype (int): Element type.

		Returns:
			np.ndarray: Indices of the cells of that type.
		'''
		return np.where(self._eltype == eltype)[0]

	def find_point_in_cell(self,inode:int):
		r'''
		Local indices of the cells that contain a point.

		Args:
			inode (int): Local index of the point.

		Returns:
			np.ndarray: Indices of the cells that contain it.
		'''
		return np.where(np.any(np.isin(self._conec,inode),axis=1))[0]

	def size(self,pointData:bool):
		r'''
		Number of local points or cells.

		Args:
			pointData (bool): Return the number of points (True) or cells (False).

		Returns:
			int: Number of local points or cells.
		'''
		return self.npoints if pointData else self.ncells

	@cr('Mesh.cellcenters')
	def cellcenters(self):
		r'''
		Compute the cell centers.

		Returns:
			np.ndarray: Cell centers (ncells,ndim); (ncells,2) for a 2D structured mesh.
		'''
		# Average of the nodes of each cell, from the local connectivity. This
		# works on any partition; rebuilding a structured grid from the unique
		# coordinates (as done before) only works when a rank holds the whole
		# grid, so it failed in parallel. Same result as the grid on a full mesh
		xyzc = cellCenters(self._xyz,self._conec)
		# A 2D structured mesh keeps (ncells,2)
		if self.type == 'STRUCT2D': xyzc = np.ascontiguousarray(xyzc[:,:2])
		return xyzc
	
	@cr('Mesh._compute_cell_connectivity')
	def _compute_cell_connectivity(self):
		r'''
		Neighbors of each cell, the cells that share an edge with it.

		Returns:
			np.ndarray: Neighbors of each cell (ncells,nmax), padded with -1 to the largest number of neighbors.
		'''
		# Step 1: Create a dictionary to store the edges and their corresponding cells
		edge_dict = edge_to_cells(self.connectivity)  # Dictionary mapping edges to cells

		# Neighbors dictionary assigning the neighbors to each cell
		adjacency_dict = cell_adjacency(edge_dict)

		# Step 3: Pad the neighbors list with -1s
		max_len = max(len(adjacency_dict[cell]) for cell in range(self.ncells))
		padded_neighbors = np.array([list(adjacency_dict[cell]) + [-1] * (max_len - len(adjacency_dict[cell])) for cell in range(self.ncells)], dtype=np.int32)

		return padded_neighbors

	@cr('Mesh.wall_normals')
	def wall_normals(self) -> np.ndarray:
		r'''
		Compute the unit wall normals of every cell, tangent to the cell and normal to its walls.

		Every cell must have the same number of nodes.

		Returns:
			np.ndarray: Wall normals (ncells,3*nnodcell), in the dtype of xyz; wall i joins nodes i and i+1 and its normal is in columns 3*i to 3*i+2.
		'''

		# All the cells at once. Assumes every cell has the same number of edges.
		return mesh_wall_normals(self._xyz,self._conec,self.normal)

	def point_weights(self,ndim:int=1,dtype=np.double) -> np.ndarray:
		r'''
		Weight 1/k of each row of point data, with k the number of ranks that hold the point.

		The points on the boundaries between partitions are repeated on every rank that
		holds them; pass these weights as W to the reduced order models (times any other
		weight) to count every point once. All ones in serial. Collective: every rank must
		call it.

		Args:
			ndim (int, optional): Rows per point, the components of the field (default: ``1``).
			dtype (np.dtype, optional): Data type of the weights, that of the data (default: ``np.double``).

		Returns:
			np.ndarray: Weight of each local row (npoints*ndim,).
		'''
		return self.partition_table.shared_points(self.pointOrder,ndim)[0].astype(dtype)

	def owned_points(self,ndim:int=1) -> np.ndarray:
		r'''
		Rows of point data owned by this rank: a point repeated on several ranks is owned by the lowest one.

		Keeping the owned rows counts every point once in the error metrics, the gathers
		and the reduced order models. All true in serial. Collective: every rank must call it.

		Args:
			ndim (int, optional): Rows per point, the components of the field (default: ``1``).

		Returns:
			np.ndarray: Whether this rank owns each local row (npoints*ndim,).
		'''
		return self.partition_table.shared_points(self.pointOrder,ndim)[1]

	def unmask_points(self,values:np.ndarray,ndim:int=1) -> np.ndarray:
		r'''
		Rows of all the local points from the rows of the owned points: the inverse of keeping the owned rows.

		Each repeated point gets the rows of the rank that owns it, for example to turn
		modes computed on the owned rows into a field of all the local points. Collective:
		every rank must call it.

		Args:
			values (np.ndarray): Rows of the owned points, in local order (nowned*ndim,...).
			ndim (int, optional): Rows per point, the components of the field (default: ``1``).

		Returns:
			np.ndarray: Rows of all the local points (npoints*ndim,...).
		'''
		return self.partition_table.unmask_points(values,self.pointOrder,ndim)

	@cr('Mesh.reshape')
	def reshape_var(self,var:str,info:dict):
		r'''
		Reshape a field with several components to one row per point or cell.

		A 2D structured mesh gets a zero third component for vectors with two
		components.

		Args:
			var (np.ndarray): Field values (ndim*n,).
			info (dict): Field information: ``'point'`` and ``'ndim'``, as returned by Dataset.info.

		Returns:
			np.ndarray: Field as (n,ndim), or unchanged if it has one component.
		'''
		# Obtain number of points from the mesh
		npoints = self.size(info['point'])
		# Only reshape the variable if ndim > 1
		out = np.ascontiguousarray(var.reshape((npoints,info['ndim']),order='C') if info['ndim'] > 1 else var)
		# Build 3D vector in case of 2D array
		if self.type == 'STRUCT2D' and info['ndim'] == 2:
			out = np.hstack((out,np.zeros((npoints,1))))
		return out

	@cr('Mesh.save')
	def save(self,fname:str,**kwargs):
		r'''
		Save the mesh; the format comes from the extension (.pkl or .h5).

		Args:
			fname (str): Path of the file.
			**kwargs: For h5 files: ``mode`` (``'w'``, or ``'a'`` when the file exists), ``mpio`` (parallel IO, default True) and ``nopartition`` (save without repeated points, so any number of ranks can read the file, default False).
		'''
		# Guess format from extension
		fmt = os.path.splitext(fname)[1][1:] # skip the .
		# Pickle format
		if fmt.lower() == 'pkl': 
			io.pkl_save(fname,self)
		# H5 format
		if fmt.lower() == 'h5':
			# Set default parameters
			if not 'mode' in kwargs.keys():        kwargs['mode']        = 'w' if not os.path.exists(fname) else 'a'
			if not 'mpio' in kwargs.keys():        kwargs['mpio']        = True
			if not 'nopartition' in kwargs.keys(): kwargs['nopartition'] = False
			# Save
			io.h5_save_mesh(fname,self.type,self.xyz,self.connectivity,self.eltype,self.cellOrder,self.pointOrder,self.partition_table,**kwargs)

	@classmethod
	@cr('Mesh.load')
	def load(cls,fname:str,**kwargs):
		r'''
		Load a mesh; the format comes from the extension (.pkl or .h5).

		An h5 file saved in serial, or in parallel with nopartition=True, can be
		read on any number of ranks.

		Args:
			fname (str): Path of the file.
			**kwargs: For h5 files: ``mpio`` (parallel IO, default True).

		Returns:
			Mesh: The loaded mesh.
		'''
		# Guess format from extension
		fmt = os.path.splitext(fname)[1][1:] # skip the .
		# Pickle format
		if fmt.lower() == 'pkl': 
			return io.pkl_load(fname)
		# H5 format
		if fmt.lower() == 'h5':
			if not 'mpio' in kwargs.keys(): kwargs['mpio'] = True
			mtype, xyz, conec, eltype, cellO, pointO, ptable = io.h5_load_mesh(fname,**kwargs)
			return cls(mtype,xyz,conec,eltype,cellO,pointO,ptable)
		raiseError('Cannot load file <%s>!'%fname)

	@classmethod
	@cr('Mesh.new_struct2D')
	def new_struct2D(cls,nx:int,ny:int,x:np.ndarray,y:np.ndarray,dimsx:list,dimsy:list,ptable=None):
		r'''
		New 2D structured mesh of quadrangles.

		The coordinates are given either explicitly or as equispaced points between two bounds.

		Args:
			nx (int): Number of points in x.
			ny (int): Number of points in y.
			x (np.ndarray): Coordinates in x (nx,), or None to use dimsx.
			y (np.ndarray): Coordinates in y (ny,), or None to use dimsy.
			dimsx (list): Bounds [xmin, xmax], used when x is None.
			dimsy (list): Bounds [ymin, ymax], used when y is None.
			ptable (PartitionTable, optional): Partition table of the mesh (default: ``None``, one partition with all the cells and points).

		Returns:
			Mesh: Mesh of nx*ny points (with z = 0) and (nx-1)*(ny-1) cells.
		'''
		xyz    = _struct2d_compute_xyz(nx,ny,x,y,dimsx,dimsy)
		conec  = _struct2d_compute_conec(nx,ny,xyz)
		eltype = 3*np.ones(((nx-1)*(ny-1),),np.uint8)
		cellO  = np.arange((nx-1)*(ny-1),dtype=np.int32)
		pointO = np.arange(nx*ny,dtype=np.int32)
		if ptable is None: ptable = PartitionTable.new(1,cellO.shape[0],pointO.shape[0]) # serial, one partition
		return cls('STRUCT2D',xyz,conec,eltype,cellO,pointO,ptable)

	@classmethod
	@cr('Mesh.new_struct3D')
	def new_struct3D(cls,nx:int,ny:int,nz:int,x:np.ndarray,y:np.ndarray,z:np.ndarray,dimsx:list,dimsy:list,dimsz:list,ptable=None):
		r'''
		New 3D structured mesh of hexahedra.

		The coordinates are given either explicitly or as equispaced points between two bounds.

		Args:
			nx (int): Number of points in x.
			ny (int): Number of points in y.
			nz (int): Number of points in z.
			x (np.ndarray): Coordinates in x (nx,), or None to use dimsx.
			y (np.ndarray): Coordinates in y (ny,), or None to use dimsy.
			z (np.ndarray): Coordinates in z (nz,), or None to use dimsz.
			dimsx (list): Bounds [xmin, xmax], used when x is None.
			dimsy (list): Bounds [ymin, ymax], used when y is None.
			dimsz (list): Bounds [zmin, zmax], used when z is None.
			ptable (PartitionTable, optional): Partition table of the mesh (default: ``None``, one partition with all the cells and points).

		Returns:
			Mesh: Mesh of nx*ny*nz points and (nx-1)*(ny-1)*(nz-1) cells.
		'''
		xyz    = _struct3d_compute_xyz(nx,ny,nz,x,y,z,dimsx,dimsy,dimsz)
		conec  = _struct3d_compute_conec(nx,ny,nz,xyz)
		eltype = 5*np.ones(((nx-1)*(ny-1)*(nz-1),),np.uint8)
		cellO  = np.arange((nx-1)*(ny-1)*(nz-1),dtype=np.int32)
		pointO = np.arange(nx*ny*nz,dtype=np.int32)
		if ptable is None: ptable = PartitionTable.new(1,cellO.shape[0],pointO.shape[0]) # serial, one partition
		return cls('STRUCT3D',xyz,conec,eltype,cellO,pointO,ptable)

	@classmethod
	@cr('Mesh.from_pyQvarsi')
	def from_pyQvarsi(cls,mesh,ptable=None,sod:bool=False):
		r'''
		Build an unstructured mesh from a pyQvarsi mesh.

		Args:
			mesh (pyQvarsi.Mesh): Mesh to convert.
			ptable (PartitionTable, optional): Partition table of the mesh (default: ``None``).
			sod (bool, optional): Use the VTK connectivity of a spectral element mesh (default: ``False``).

		Returns:
			Mesh: The converted mesh.
		'''
		eltype = np.array([ALYA2ELTYP[t] for t in mesh.eltype_linear],np.uint8)
		return cls('UNSTRUCT',mesh.xyz,mesh.connectivity_vtk if sod else mesh.connectivity,eltype,mesh.leinv_linear,mesh.lninv,ptable)

	@property
	def type(self):
		r'''str: Mesh type, ``'STRUCT2D'``, ``'STRUCT3D'`` or ``'UNSTRUCT'``.'''
		return self._type
	@property
	def npoints(self):
		r'''int: Number of local points.'''
		return self._xyz.shape[0]
	@property
	def npointsG(self):
		r'''int: Sum of the local points over the ranks (shared points counted once per rank).'''
		return mpi_reduce(self.npoints,op='sum',all=True)
	@property
	def npointsG2(self):
		r'''int: Number of global points, from the largest global point index.'''
		if self.pointOrder.shape[0] > 0:
			npoints = self.pointOrder.max()
		else:
			npoints = 0
		return mpi_reduce(npoints,op='max',all=True) + 1
	@property
	def ndim(self):
		r'''int: Number of space dimensions: 2 for a 2D structured mesh (whose points keep a zero z coordinate), otherwise the number of coordinates of the points.'''
		return 2 if self.type == 'STRUCT2D' else self._xyz.shape[1]
	@property
	def ncells(self):
		r'''int: Number of local cells.'''
		return self._eltype.shape[0]
	@property
	def ncellsG(self):
		r'''int: Number of global cells, summed over the ranks.'''
		return mpi_reduce(self.ncells,op='sum',all=True)
	@property
	def ncellsG2(self):
		r'''int: Number of global cells, from the largest global cell index.'''
		return mpi_reduce(self.cellOrder.max() if self.cellOrder.shape[0] > 0 else 0,op='max',all=True) + 1
	@property
	def nnodcell(self):
		r'''int: Number of nodes per cell (columns of the connectivity).'''
		return self._conec.shape[1]

	@property
	def xyz(self):
		r'''np.ndarray: Local point coordinates (npoints,ndim).'''
		return self._xyz
	@property
	def x(self):
		r'''np.ndarray: Local x coordinates (npoints,).'''
		return self._xyz[:,0]
	@property
	def y(self):
		r'''np.ndarray: Local y coordinates (npoints,).'''
		return self._xyz[:,1]
	@property
	def z(self):
		r'''np.ndarray: Local z coordinates (npoints,).'''
		return self._xyz[:,2]
	@property
	def xyzc(self):
		r'''np.ndarray: Cell centers (ncells,ndim), computed on first use.'''
		if self._xyzc is None: self._xyzc = self.cellcenters()
		return self._xyzc
	@property
	def normal(self):
		r'''np.ndarray: Cell normals (ncells,3), with the area of the cell as length, computed on first use.'''
		if self._normal is None: self._normal = normals(self._xyz,self._conec)
		return self._normal
	@property
	def wall_normal(self):
		r'''np.ndarray: Unit wall normals (ncells,3*nnodcell), computed on first use; see wall_normals.'''
		if self._wall_normal is None: self._wall_normal = self.wall_normals()
		return self._wall_normal

	@property
	def connectivity(self):
		r'''np.ndarray: Local connectivity (ncells,nnodcell).'''
		return self._conec
	@property
	def cell_connectivity(self):
		r'''
		np.ndarray: Neighbors of each cell through its edges (ncells,maxneighbors), padded with -1, computed on first use.
		'''
		if self._cell_conec is None:
			self._cell_conec = self._compute_cell_connectivity()
		return self._cell_conec
	@property
	def cellOrder(self):
		r'''np.ndarray: Global index of each local cell (ncells,).'''
		return self._cellO
	@property
	def pointOrder(self):
		r'''np.ndarray: Global index of each local point (npoints,).'''
		return self._pointO

	@property
	def partition_table(self):
		r'''PartitionTable: Partition table of the mesh.'''
		return self._ptable
	@partition_table.setter
	def partition_table(self,value):
		self._ptable = value

	@property
	def eltype(self):
		r'''np.ndarray: Element type of each cell (ncells,).'''
		return self._eltype
	@property
	def eltype2VTK(self):
		r'''np.ndarray: VTK cell type of each cell (ncells,).'''
		return np.array([ELTYPE2VTK[t] for t in self._eltype],np.uint8)
	@property
	def eltype2ENSI(self):
		r'''str: EnSight element type of the first cell.'''
		return ELTYPE2ENSI[self._eltype[0]]


def _struct2d_compute_xyz(nx:int,ny:int,x:np.ndarray,y:np.ndarray,dimsx:list,dimsy:list):
	r'''
	Points of a 2D structured mesh.

	Args:
		nx (int): Number of points in x.
		ny (int): Number of points in y.
		x (np.ndarray): Coordinates in x (nx,), or None for nx equispaced points in dimsx.
		y (np.ndarray): Coordinates in y (ny,), or None for ny equispaced points in dimsy.
		dimsx (list): Bounds [xmin, xmax], used when x is None.
		dimsy (list): Bounds [ymin, ymax], used when y is None.

	Returns:
		np.ndarray: Point coordinates (nx*ny,3), with z = 0 and x the slowest index.
	'''
	if x is None:
		dx = (dimsx[1] - dimsx[0])/(nx - 1.)
		x  = dx*np.arange(nx) + dimsx[0]
	if y is None:
		dy = (dimsy[1] - dimsy[0])/(ny - 1.)
		y  = dy*np.arange(ny) + dimsy[0]
	xx, yy = np.meshgrid(x,y,indexing='ij')
	xy = np.zeros((nx*ny,3),dtype=np.double)
	xy[:,0] = xx.reshape((nx*ny,),order='C')
	xy[:,1] = yy.reshape((nx*ny,),order='C')
	return xy

def _struct2d_compute_conec(nx:int,ny:int,xyz:np.ndarray):
	r'''
	Connectivity of a 2D structured mesh of quadrangles.

	Args:
		nx (int): Number of points in x.
		ny (int): Number of points in y.
		xyz (np.ndarray): Point coordinates (nx*ny,3).

	Returns:
		np.ndarray: Connectivity ((nx-1)*(ny-1),4).
	'''
	# Obtain the ids
	idx  = np.lexsort((xyz[:,1],xyz[:,0]))
	idx2 = idx.reshape((nx,ny))
	# Create connectivity array
	conec = np.zeros(((nx-1)*(ny-1),4),dtype=np.int32)
	conec[:,0] = idx2[:-1,:-1].ravel()
	conec[:,1] = idx2[:-1,1:].ravel()
	conec[:,2] = idx2[1:,1:].ravel()
	conec[:,3] = idx2[1:,:-1].ravel()
	return conec


def _struct3d_compute_xyz(nx:int,ny:int,nz:int,x:np.ndarray,y:np.ndarray,z:np.ndarray,dimsx:list,dimsy:list,dimsz:list):
	r'''
	Points of a 3D structured mesh.

	Args:
		nx (int): Number of points in x.
		ny (int): Number of points in y.
		nz (int): Number of points in z.
		x (np.ndarray): Coordinates in x (nx,), or None for nx equispaced points in dimsx.
		y (np.ndarray): Coordinates in y (ny,), or None for ny equispaced points in dimsy.
		z (np.ndarray): Coordinates in z (nz,), or None for nz equispaced points in dimsz.
		dimsx (list): Bounds [xmin, xmax], used when x is None.
		dimsy (list): Bounds [ymin, ymax], used when y is None.
		dimsz (list): Bounds [zmin, zmax], used when z is None.

	Returns:
		np.ndarray: Point coordinates (nx*ny*nz,3), with x the slowest index.
	'''
	if x is None:
		dx = (dimsx[1] - dimsx[0])/(nx - 1.)
		x  = dx*np.arange(nx) + dimsx[0]
	if y is None:
		dy = (dimsy[1] - dimsy[0])/(ny - 1.)
		y  = dy*np.arange(ny) + dimsy[0]
	if z is None:
		dz = (dimsz[1] - dimsz[0])/(nz - 1.)
		z  = dz*np.arange(nz) + dimsz[0]
	xx, yy, zz = np.meshgrid(x,y,z,indexing='ij')
	xyz = np.zeros((nx*ny*nz,3),dtype=np.double)
	xyz[:,0] = xx.reshape((nx*ny*nz,),order='C')
	xyz[:,1] = yy.reshape((nx*ny*nz,),order='C')
	xyz[:,2] = zz.reshape((nx*ny*nz,),order='C')
	return xyz

def _struct3d_compute_conec(nx:int,ny:int,nz:int,xyz:np.ndarray):
	r'''
	Connectivity of a 3D structured mesh of hexahedra.

	Args:
		nx (int): Number of points in x.
		ny (int): Number of points in y.
		nz (int): Number of points in z.
		xyz (np.ndarray): Point coordinates (nx*ny*nz,3).

	Returns:
		np.ndarray: Connectivity ((nx-1)*(ny-1)*(nz-1),8).
	'''
	# Obtain the ids
	idx  = np.lexsort((xyz[:,2],xyz[:,1],xyz[:,0]))
	idx2 = idx.reshape((nx,ny,nz))
	# Create connectivity array
	conec = np.zeros(((nx-1)*(ny-1)*(nz-1),8),dtype=np.int32)
	conec[:,0] = idx2[:-1,:-1,:-1].ravel()
	conec[:,1] = idx2[:-1,:-1,1:].ravel()
	conec[:,2] = idx2[:-1,1:,1:].ravel()
	conec[:,3] = idx2[:-1,1:,:-1].ravel()
	conec[:,4] = idx2[1:,:-1,:-1].ravel()
	conec[:,5] = idx2[1:,:-1,1:].ravel()
	conec[:,6] = idx2[1:,1:,1:].ravel()
	conec[:,7] = idx2[1:,1:,:-1].ravel()
	return conec
