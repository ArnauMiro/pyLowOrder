#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - geometry.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np
from collections import defaultdict, deque

from ..utils.gpu import cp
from ..utils     import cr_nvtx as cr, mpi_reduce


@cr('math.euclidean_d')
def euclidean_d(X):
	r'''
	Euclidean distances between the columns of a matrix distributed over the MPI ranks.

	Each column is a snapshot (for example one simulation) and the rows are
	the points of the mesh, split over the ranks.

	Args:
		X (np.ndarray): Local rows of the data matrix (Ni,M).

<<<<<<< HEAD
	Args:

		- X: NxM Data matrix with N points in the mesh for M simulations

	Returns:

		- D: MxM distance matrix 
=======
	Returns:
		np.ndarray: Distance matrix (M,M), the same on every rank.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	p = cp if type(X) is cp.ndarray else np
	# Extract dimensions
	_,M = X.shape
	# Initialize distance matrix
	D = p.zeros((M,M),X.dtype)
	for i in range(M):
		for j in range(i+1,M,1):
			# Local sum on the partition
			d2 = p.sum((X[:,i]-X[:,j])*(X[:,i]-X[:,j]))
			# Global sum over the partitions
			dG = p.sqrt(mpi_reduce(d2,all=True))
			# Fill output
			D[i,j] = dG
			D[j,i] = dG
	# Return the mdistance matrix
	return D


@cr('math.cellCenters')
def cellCenters(xyz:np.ndarray,conec:np.ndarray) -> np.ndarray:
	r'''
	Cell centers of a mesh, as the mean of the nodes of each cell.

	Args:
		xyz (np.ndarray): Node positions (npoints,ndim).
		conec (np.ndarray): Connectivity (ncells,nnodcell); -1 pads cells with fewer nodes.

	Returns:
		np.ndarray: Cell centers (ncells,ndim).
	'''
	p = cp if type(xyz) is cp.ndarray else np
	xyz_cen = p.zeros((conec.shape[0],xyz.shape[1]),xyz.dtype)
	for ielem in range(conec.shape[0]):
		# Get the values of the field and the positions of the element
		c = conec[ielem,conec[ielem,:]>=0]
		xyz_cen[ielem,:] = p.mean(xyz[c,:],axis=0)
	return xyz_cen


@cr('math.normals')
def normals(xyz:np.ndarray,conec:np.ndarray) -> np.ndarray:
	r'''
	Cell normals of a surface mesh.

	The normal is the sum of the cross products of the node positions relative to
	the cell center, so its length is the area of the cell.

	Args:
		xyz (np.ndarray): Node positions (npoints,3).
		conec (np.ndarray): Connectivity (ncells,nnodcell); -1 pads cells with fewer nodes.

	Returns:
		np.ndarray: Cell normals (ncells,3).
	'''
	p = cp if type(xyz) is cp.ndarray else np
	normals = p.zeros(((conec.shape[0],3)),xyz.dtype)
	for ielem in range(conec.shape[0]):
		# Get the values of the field and the positions of the element
		c     = conec[ielem,conec[ielem,:]>=0]
		xyzel =  xyz[c,:]
		# Compute centroid
		cen  = p.mean(xyzel,axis=0)
		# Compute normal
		for inod in range(len(c)):
			u = xyzel[inod]   - cen
			v = xyzel[inod-1] - cen
			normals[ielem,:] += 0.5*p.cross(u,v)
	return normals


@cr('math.edge_to_cells')
def edge_to_cells(conec:np.ndarray) -> dict:
	r'''
	Map each edge of a mesh to the cells that share it.

	Each edge is keyed by its two node indices in increasing order; the nodes of
	each cell are assumed to be in cyclic order.

	Args:
		conec (np.ndarray): Connectivity (ncells,nnodcell).

	Returns:
		dict: Edge (tuple of two node indices) to the set of cells that contain it.
	'''
	ncells = conec.shape[0]
	edge_to_cells = defaultdict(set)

	for cell_id in range(ncells):
		# Get the nodes of the cell
		cell_nodes = conec[cell_id]
		for i in range(len(cell_nodes)):
			# We are assuming the nodes are ciclically ordered.
			v1, v2 = sorted([cell_nodes[i], cell_nodes[(i+1) % len(cell_nodes)]]) # Sort IDs
			# Edges are undirected: the sorted pair is the only key, as the compiled version
			edge_to_cells[(v1, v2)].add(cell_id)  # Associate the cell with the edge
	return edge_to_cells


@cr('math.cell_adjacency')
def cell_adjacency(edge_dict) -> dict:
	r'''
	Map each cell to its neighbours, the cells that share an edge with it.

	Args:
		edge_dict (dict): Edges to cells, as returned by edge_to_cells.

	Returns:
		dict: Cell index to the set of neighbouring cells.
	'''
	cell_adjacency = defaultdict(set)

	for _, cells in edge_dict.items():
		cells = list(cells)
		if len(cells) == 2:  # If there are two cells sharing the edge
			c1, c2 = cells
			cell_adjacency[c1].add(c2)
			cell_adjacency[c2].add(c1)

	return cell_adjacency


@cr('math.fix_coherence')
def fix_normals_coherence(normals, edge_dict, adjacency, num_cells) -> np.ndarray:
<<<<<<< HEAD
	'''
	Ensure that the normals of the cells are coherent. (i.e. they point all in the same direction).

	Args:
		- normals: Array of normals of the cells
		- edge_dict: Dictionary mapping edges to cells sharing that edge.
		- adjacency: Dictionary mapping cells to their neighbors.
		- num_cells: Number of cells in the mesh
	
	Returns:
		- normals: Array of normals of the cells
	
=======
	r'''
	Make the normals of a surface mesh point to the same side.

	Starting from a border cell, a breadth first search inverts every neighbour
	whose normal points against the current cell. Then, if the average normal of
	the border cells points against the average normal of the other cells, all
	the normals are inverted.

	Args:
		normals (np.ndarray): Cell normals (ncells,ndim); changed in place.
		edge_dict (dict): Edges to cells, as returned by edge_to_cells.
		adjacency (dict): Cells to neighbours, as returned by cell_adjacency.
		num_cells (int): Number of cells.

	Returns:
		np.ndarray: Coherent normals (ncells,ndim).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	# Find the cells that are on the border
	border_cells = set()
	for _, faces in edge_dict.items():
		if len(faces) == 1:  # If the edge is on the border
			border_cells.add(next(iter(faces)))  # Add the cell to the border cells

	# Propagate the normals using a BFS algorithm
	visited = np.zeros(num_cells, dtype=bool)
	queue = deque([next(iter(border_cells))])  # Start from a border cell
	visited[queue[0]] = True

	while queue:
		current = queue.popleft()
		for neighbor in adjacency[current]:
			if not visited[neighbor]:
				# Check if the normals are consistent
				if np.dot(normals[current], normals[neighbor]) < 0:
					normals[neighbor] *= -1  # Invert the normal

				visited[neighbor] = True
				queue.append(neighbor)

	# Adjust the normals of the border cells
	border_normals = normals[list(border_cells)]
	avg_internal_normal = np.mean(normals[~np.isin(range(num_cells), list(border_cells))], axis=0)

	# If the average normal of the border cells is pointing inwards, invert all the normals
	if np.dot(np.mean(border_normals, axis=0), avg_internal_normal) < 0:
		normals *= -1

	return normals



@cr('math.wall_normals')
def wall_normals(nodes_idx, nodes_xyz, surf_normal) -> list:
	r'''
	Unit normals to the walls of one cell of a surface mesh.

<<<<<<< HEAD
	Args:
		- nodes_idx (list or np.ndarray) : List or array of the node indices of the cell
		- nodes_xyz (list or np.ndarray) : List or array of the node coordinates of the cell
		- surf_normal (np.ndarray) : Normal to the plane of the cell
=======
	For a triangle, the wall normals are the three vectors normal to its sides.
	They lie in the plane of the cell (orthogonal to its normal) and point
	outwards; convex cells are assumed.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35

	Args:
		nodes_idx (np.ndarray): Node indices of the cell, in cyclic order (nnod,).
		nodes_xyz (np.ndarray): Node positions of the cell (nnod,3).
		surf_normal (np.ndarray): Normal of the cell (3,).

	Returns:
<<<<<<< HEAD
		[list, list]:	

			- cell_edges: List of graph edges representing the element walls (node indices)
			- wall_normals: List of the unitary wall normals

=======
		tuple[list, list]: Walls as pairs of node indices (i, i+1) and their unit normals, one array (3,) per wall.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	num_nodes = len(nodes_xyz)
	wall_normals = []
	cell_edges = []
	# Iterate over each edge of the cell
	for i in range(num_nodes):
		v1, v2 = nodes_xyz[i], nodes_xyz[(i + 1) % num_nodes]  # Get the edge vertices
		edge = tuple([nodes_idx[i], nodes_idx[(i + 1) % num_nodes]])
		edge_vector = v2 - v1  # Get the edge vector

		edge_normal = np.cross(edge_vector, surf_normal)  # Compute the edge normal
		edge_normal /= np.linalg.norm(edge_normal)  # Normalize the edge normal

		# Ensure the edge normal is pointing outwards (assumes convex polygon)
		auxiliary_node = nodes_xyz[(i+2) % num_nodes]
		midpoint = (v1 + v2) / 2

		if np.dot(midpoint - auxiliary_node, edge_normal) < 0:
			edge_normal *= -1

		wall_normals.append(edge_normal)
		cell_edges.append(edge)

	return cell_edges, wall_normals


@cr('math.mesh_wall_normals')
def mesh_wall_normals(xyz, conec, normals) -> np.ndarray:
	r'''
	Unit normals to the walls of every cell of a surface mesh.

	Same as wall_normals applied to each cell, in a single call. Every cell must
	have the same number of nodes.

	Args:
		xyz (np.ndarray): Node positions (npoints,3).
		conec (np.ndarray): Connectivity (ncells,nnodcell).
		normals (np.ndarray): Cell normals (ncells,3).

	Returns:
		np.ndarray: Wall normals (ncells,3*nnodcell); wall i joins nodes i and i+1 of the cell and its normal is in columns 3*i to 3*i+2.
	'''
	p   = cp if type(xyz) is cp.ndarray else np
	v1  = xyz[conec]                 # node i of each wall   (ncells,nnodcell,3)
	v2  = p.roll(v1,-1,axis=1)       # node i+1
	aux = p.roll(v1,-2,axis=1)       # node i+2
	wn  = p.cross(v2 - v1, normals[:,None,:])
	wn /= p.linalg.norm(wn,axis=2,keepdims=True)
	# Outwards: invert when (midpoint of the wall - node i+2) . normal is negative
	dot = p.sum(((v1 + v2)/2 - aux)*wn,axis=2)
	wn  = p.where((dot < 0)[:,:,None],-wn,wn)
	return wn.reshape(conec.shape[0],-1)
