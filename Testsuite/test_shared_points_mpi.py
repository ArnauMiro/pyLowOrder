#!/usr/bin/env python
#
# pyLOM Testsuite
# Points shared between partitions regression test
#
# Last revision: 17/12/2026
import sys
import traceback

import numpy as np


NX, NY = 12, 4 # quad elements along x and y
NT     = 8     # snapshots
NDIM   = 2     # components of the field


def build_global():
	'''Nodes, elements and field of the whole mesh, the same on every rank.'''
	x, y  = np.meshgrid(np.linspace(0.,1.,NX+1),np.linspace(0.,1.,NY+1),indexing='xy')
	xyz   = np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
	node  = lambda i,j: j*(NX+1) + i
	conec = np.array([[node(i,j),node(i+1,j),node(i+1,j+1),node(i,j+1)] for j in range(NY) for i in range(NX)],np.int64)
	t     = np.linspace(0.,1.,NT)
	# Two components per node, interleaved: rows 2*p and 2*p+1
	u     = np.sin(np.pi*xyz[:,0,None] + t[None,:]) * np.cos(np.pi*xyz[:,1,None])
	v     = np.cos(2*np.pi*xyz[:,0,None] - 3*t[None,:]) * xyz[:,1,None] + xyz[:,0,None]*t[None,:]**2
	field = np.empty((NDIM*xyz.shape[0],NT)); field[0::2], field[1::2] = u, v
	return xyz, conec, field


def partition(pyLOM,conec,nparts):
	'''Elements of each partition (split partway through the rows of elements) and their nodes.'''
	elems = [np.arange(*pyLOM.utils.worksplit(0,conec.shape[0],r,nWorkers=nparts)) for r in range(nparts)]
	nodes = [np.unique(conec[e]) for e in elems]
	return elems, nodes


def check(pyLOM):
	rank, size = pyLOM.utils.MPI_RANK, pyLOM.utils.MPI_SIZE
	xyz, conec, field = build_global()
	elems, nodes = partition(pyLOM,conec,size)
	# Expected number of ranks of each node and its owner, the lowest of them
	k_ref, own_ref = np.zeros(xyz.shape[0],int), np.full(xyz.shape[0],size)
	for r in range(size):
		k_ref[nodes[r]] += 1
		own_ref[nodes[r]] = np.minimum(own_ref[nodes[r]],r)
	# Local mesh and dataset, the nodes of the elements of this rank (shared ones repeated)
	mynodes = nodes[rank]
	ptable  = pyLOM.PartitionTable(size,np.arange(1,size+1),np.array([e.size for e in elems]),np.array([n.size for n in nodes]),has_master=False)
	lconec  = np.searchsorted(mynodes,conec[elems[rank]]).astype(np.int32)
	mesh    = pyLOM.Mesh('UNSTRUCT',xyz[mynodes],lconec,np.full(elems[rank].size,3,np.int32),elems[rank].astype(np.int32),mynodes.astype(np.int32),ptable)
	rows    = (NDIM*mynodes[:,None] + np.arange(NDIM)).ravel()
	X       = np.ascontiguousarray(field[rows])
	dset    = pyLOM.Dataset(xyz=xyz[mynodes],ptable=ptable,order=mynodes,point=True,vars={'time':{'idim':0,'value':np.linspace(0.,1.,NT)}},U={'ndim':NDIM,'value':X})

	# Weights 1/k and owned rows, the same from the mesh and the dataset
	W, own = dset.point_weights(NDIM), dset.owned_points(NDIM)
	np.testing.assert_array_equal(W,np.repeat(1./k_ref[mynodes],NDIM))
	np.testing.assert_array_equal(own,np.repeat(own_ref[mynodes] == rank,NDIM))
	np.testing.assert_array_equal(mesh.point_weights(NDIM),W)
	np.testing.assert_array_equal(mesh.owned_points(NDIM),own)
	nown = pyLOM.utils.mpi_reduce(np.bincount(mynodes[own[::NDIM]],minlength=xyz.shape[0]),op='sum',all=True)
	np.testing.assert_array_equal(nown,np.ones(xyz.shape[0],int))
	np.testing.assert_allclose(pyLOM.utils.mpi_reduce(W.sum(),op='sum',all=True),NDIM*xyz.shape[0])
	# Cell data has no shared points
	dcell = pyLOM.Dataset(xyz=xyz[mynodes],ptable=ptable,order=mynodes,point=False)
	assert dcell.point_weights(NDIM).min() == 1. and dcell.owned_points(NDIM).all()

	# POD with the weights and on the owned rows: the POD of the whole field
	Xg   = field - field.mean(axis=1,keepdims=True)
	_, Sref, VTref = np.linalg.svd(Xg,full_matrices=False)
	Uw, Sw, Vw = pyLOM.POD.run(X,remove_mean=True,W=W)
	Um, Sm, Vm = pyLOM.POD.run(np.ascontiguousarray(X[own]),remove_mean=True)
	np.testing.assert_allclose(Sw[:4]/Sref[0],Sref[:4]/Sref[0],atol=1e-10)
	np.testing.assert_allclose(Sm[:4]/Sref[0],Sref[:4]/Sref[0],atol=1e-10)
	np.testing.assert_allclose(np.abs(Vw[:4]),np.abs(VTref[:4]),atol=1e-10)
	# Modes of the owned rows rebuilt on all the local rows: the weighted modes
	np.testing.assert_allclose(dset.unmask_points(np.ascontiguousarray(Um[:,:4]),NDIM),Uw[:,:4],atol=1e-10)
	np.testing.assert_allclose(mesh.unmask_points(np.ascontiguousarray(Um[:,:4]),NDIM),Uw[:,:4],atol=1e-10)

	# Error metrics on the owned rows: those of the whole field
	Y = np.ascontiguousarray(1.01*X + 0.001)
	np.testing.assert_allclose(pyLOM.math.RMSE(np.ascontiguousarray(X[own]),np.ascontiguousarray(Y[own])),np.sqrt(np.sum((0.01*field+0.001)**2)/np.sum(field**2)),rtol=1e-12)


def main():
	'''Run with any number of ranks, e.g. ``mpirun -n 5 python Testsuite/test_shared_points_mpi.py`` (5 ranks also share points among three of them).'''
	import pyLOM
	error = None
	try:
		check(pyLOM)
	except Exception:
		error = 'rank %d:\n%s' % (pyLOM.utils.MPI_RANK,traceback.format_exc())
	errors  = pyLOM.utils.mpi_gather([error],all=True)
	failure = '\n'.join(e for e in errors if not e is None)
	if failure: raise AssertionError(failure)
	pyLOM.pprint(0,'PASS: points shared between partitions (%d ranks)'%pyLOM.utils.MPI_SIZE)
	return 0


if __name__ == '__main__':
	sys.exit(main())
