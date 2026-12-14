#!/usr/bin/env python
#
# PYLOM Testsuite
# Fast checks of the core standards: dataset and partition table, truncation,
# energy, FFT, complex helpers, randomized and streaming QR, multi-dataset
# QR and runMulti, coherent modes, LAMINE and the mesh geometry.
# Every check runs on small synthetic data split by rows over the ranks,
# so the whole case takes a few seconds. All the outputs are independent
# of the sign or phase of the modes.
#
# Last revision: 02/12/2026
from __future__ import print_function, division

import sys, os, numpy as np
import pyLOM
from pyLOM.utils import MPI_RANK, MPI_SIZE, mpi_reduce

DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
SEED      = 42
os.makedirs(OUTDIR,exist_ok=True)


## Synthetic data: every rank builds the same global matrices and keeps its rows
rng = np.random.default_rng(SEED)
npoints, nt = 800, 40 # the exact common base needs, on every rank, more rows than the 4*nt stacked columns
ptable = pyLOM.PartitionTable.new(MPI_SIZE,npoints,npoints)
i0, i1 = ptable.partition_bounds(MPI_RANK)
rows   = slice(i0,i1)

def lowrank(m, n, rank, decay):
	'''Global m x n matrix with singular values decay**k, k < rank'''
	Ul,_ = np.linalg.qr(rng.standard_normal((m,rank)))
	Vl,_ = np.linalg.qr(rng.standard_normal((n,rank)))
	return (Ul*decay**np.arange(rank))@Vl.T

def local(A):
	'''Rows of a global matrix that belong to this rank'''
	return np.ascontiguousarray(A[rows])

def angle(A, B):
	'''Largest principal angle between the column spaces of two global matrices'''
	Qa,_ = np.linalg.qr(A); Qb,_ = np.linalg.qr(B)
	return float(np.arccos(np.clip(np.linalg.svd(Qa.T@Qb,compute_uv=False).min(),-1,1)))

def gather(A):
	'''Global matrix from the rows on each rank'''
	return np.vstack(pyLOM.utils.mpi_gather(A,all=True)) if MPI_SIZE > 1 else A


## Partition table: the points are split as evenly as possible
pt3 = pyLOM.PartitionTable.new(3,10,10)
pyLOM.pprint(0,'TSUITE ptable_points =',pt3.n_partitions,*pt3.Points)
pyLOM.pprint(0,'TSUITE ptable_total  =',mpi_reduce(i1-i0,op='sum',all=True))


## Dataset: X stacks the fields point by point, [U_x, U_y, P] for every point
xyz  = rng.random((npoints,2))
time = np.arange(nt,dtype=np.double)
Ug   = rng.random((2*npoints,nt))
Pg   = rng.random((npoints,nt))
d    = pyLOM.Dataset(xyz=local(xyz),ptable=ptable,order=np.arange(i0,i1),point=True,
	vars = {'time':{'idim':0,'value':time}},
	U    = {'ndim':2,'value':np.ascontiguousarray(Ug[2*i0:2*i1])},
	P    = {'ndim':1,'value':local(Pg)},
)
Xg = np.empty((3*npoints,nt)); Xg[0::3] = Ug[0::2]; Xg[1::3] = Ug[1::2]; Xg[2::3] = Pg
X  = d.X('U','P')
pyLOM.pprint(0,'TSUITE dataset_X     =',mpi_reduce(len(d),op='sum',all=True),X.shape[1],mpi_reduce(np.abs(X-Xg[3*i0:3*i1]).max(),op='max',all=True))
pyLOM.pprint(0,'TSUITE dataset_getdim=',mpi_reduce(np.abs(d.get_dim('U',1)-Ug[2*i0+1:2*i1:2]).max(),op='max',all=True))
# Fields can be added, renamed and deleted
d.add_field('Q',1,local(Pg)*2)
d.rename('R','Q')
names = sorted(d.fieldnames)
d.delete('R')
pyLOM.pprint(0,'TSUITE dataset_fields=',len(names),int('R' in names),int('Q' in names),len(d.fieldnames))
# Save and load keep the data
d.save(os.path.join(OUTDIR,'dataset.h5'),mode='w')
d2 = pyLOM.Dataset.load(os.path.join(OUTDIR,'dataset.h5'),ptable=ptable)
pyLOM.pprint(0,'TSUITE dataset_io    =',mpi_reduce(np.abs(d2.X('U','P')-X).max(),op='max',all=True),float(np.abs(d2.get_variable('time')-time).max()))


# Random sensors keep the fields with several components, and a sensor dataset
# saved without partitions loads back with the same values
sd   = d.select_random_sensors(12,np.array([0.,1.,0.,1.]),['U','P'],seed=SEED)
ig   = np.array([np.flatnonzero(np.all(xyz == p,axis=1))[0] for p in sd.xyz],dtype=np.int64)
errU = max([float(np.abs(sd.get_dim('U',c)-Ug[2*ig+c]).max()) for c in (0,1)]) if len(ig) > 0 else 0.
errP = float(np.abs(sd['P']-Pg[ig]).max()) if len(ig) > 0 else 0.
sd.save(os.path.join(OUTDIR,'sensors.h5'),nopartition=True,mode='w')
sd2  = pyLOM.Dataset.load(os.path.join(OUTDIR,'sensors.h5'))
pyLOM.pprint(0,'TSUITE sensors       =',mpi_reduce(len(sd),op='sum',all=True),sd.fields['U']['ndim'],mpi_reduce(errU,op='max',all=True),mpi_reduce(errP,op='max',all=True),
	abs(mpi_reduce(float(np.sum(np.abs(sd2['U']))),op='sum',all=True)-mpi_reduce(float(np.sum(np.abs(sd['U']))),op='sum',all=True)))


## Reorder the points by partition: 2 x 5 nodes, 4 quads, 2 partitions of 2 quads.
## The 2 nodes on the shared edge appear in both partitions
pt2  = pyLOM.PartitionTable.new(2,4,10)
xq   = np.arange(10,dtype=np.double)[:,None]*np.ones((1,2))
conq = np.array([[0,1,6,5],[1,2,7,6],[2,3,8,7],[3,4,9,8]],dtype=np.int32)
xr   = pt2.reorder_points(xq,conq)
pyLOM.pprint(0,'TSUITE reorder       =',xr.shape[0],int(np.array_equal(xr[:,0],[0,1,2,5,6,7,2,3,4,7,8,9])))


## Truncation: r >= 1 modes, 0 < r < 1 residual, r < 0 cumulative energy of S
S = np.array([4.,3.,2.,1.,0.5,0.25])
pyLOM.pprint(0,'TSUITE truncation    =',pyLOM.POD.truncate(np.eye(6),S,np.eye(6),r=3)[1].shape[0],
	pyLOM.math.compute_truncation_residual(S,0.2),pyLOM.math.compute_truncation_residual(S,-0.9))


## Truncation with a residual counts all the singular values, also when V has more
## columns than S (randomized POD) or fewer (one dataset of runMulti). The residual keeps
## fewer modes than both, so the check fails if the count stops at either
Jt     = local(lowrank(npoints,nt,30,0.8))
Ut,St,Vt = pyLOM.POD.run(Jt,remove_mean=False,method='randomized',r=20,seed=SEED)
Nr     = pyLOM.math.compute_truncation_residual(St,5e-2)
Um,Sm,Vm = pyLOM.POD.runMulti([np.ascontiguousarray(Jt[:,:10]),np.ascontiguousarray(Jt[:,10:])],1,remove_mean=False,method='gram')
Nm     = pyLOM.math.compute_truncation_residual(Sm,5e-2)
pyLOM.pprint(0,'TSUITE truncation_V  =',int(pyLOM.POD.truncate(Ut,St,Vt,r=5e-2)[1].shape[0] == Nr),int(pyLOM.POD.truncate(Um,Sm,Vm[0],r=5e-2)[1].shape[0] == Nm),int(10 < Nm < 20))


## Energy: a reconstruction at 90% of the data recovers 1 - 0.1**2
A = local(rng.random((npoints,nt)))
pyLOM.pprint(0,'TSUITE energy        =',pyLOM.math.energy(A,np.ascontiguousarray(0.9*A)))


## FFT of a 2 Hz sine with an odd number of samples: two sided spectrum, symmetric,
## and the non equispaced version pads one zero sample (n+1 values)
n  = 101
t  = np.arange(n)*0.1
y  = np.sin(2*np.pi*2.*t)
f, P = pyLOM.math.fft(t,y)
half = f <= f[-1]/2
pyLOM.pprint(0,'TSUITE fft           =',f.shape[0],f[half][np.argmax(P[half])],np.abs(P[1:]-P[1:][::-1]).max()/P.max())
f, P = pyLOM.math.fft(t,y,equispaced=False)
pyLOM.pprint(0,'TSUITE nfft          =',f.shape[0],abs(f[np.argmax(P)]))


## Complex helpers: conj takes 1D arrays, vandermonde keeps the double precision
z = (rng.random(5)+1j*rng.random(5)).astype(np.complex128)
V = pyLOM.math.vandermonde(np.array([0.5,0.9]),np.array([0.1,-0.1]),2,4)
pyLOM.pprint(0,'TSUITE complex       =',np.abs(pyLOM.math.conj(z)-np.conj(z)).max(),V.dtype.itemsize*8)


## Randomized QR: the same seed gives the same base, and seed=-1 draws the same
## random matrix on every rank, so an exactly low rank matrix is recovered. The
## random base changes on every run, so its check is printed as a flag (1 = recovered)
A = local(lowrank(npoints,nt,8,0.8))
Q1,B1 = pyLOM.math.randomized_qr(A,12,1,seed=7)
Q2,B2 = pyLOM.math.randomized_qr(A,12,1,seed=7)
Q3,B3 = pyLOM.math.randomized_qr(A,12,1,seed=-1)
pyLOM.pprint(0,'TSUITE randomized_qr =',mpi_reduce(np.abs(Q1-Q2).max(),op='max',all=True),int(pyLOM.math.RMSE(pyLOM.math.matmul(Q3,B3),A) < 1e-12))


## Streaming QR: blocks of columns, one after another, with power iterations on
## all the data so far; compared with the modes of the joined matrix
Jg = lowrank(npoints,4*nt,60,0.85)
Q, B = pyLOM.math.init_qr_streaming(local(Jg[:,:nt]),30,3,SEED)
for ib in range(1,4):
	Q, B = pyLOM.math.update_qr_streaming(local(Jg[:,ib*nt:(ib+1)*nt]),Q,B,30,3,SEED)
U0 = np.linalg.svd(Jg,full_matrices=False)[0][:,:10]
Qg = gather(Q)
pyLOM.pprint(0,'TSUITE streaming_qr  =',B.shape[0],B.shape[1],int(angle(U0,Qg@(Qg.T@U0)) < 1e-2))


## Multi-dataset QR: orthonormal base and X_i = Q B_i for every dataset (exact common base)
Xs    = [local(Jg[:,ib*nt:(ib+1)*nt]) for ib in range(4)]
Q, Bs = pyLOM.math.multi_qr(Xs,10,method='common')
orth  = np.abs(pyLOM.math.matmulp(pyLOM.math.transpose(Q),Q)-np.eye(Q.shape[1])).max()
pyLOM.pprint(0,'TSUITE multi_qr      =',len(Bs),orth,max(pyLOM.math.RMSE(pyLOM.math.matmul(Q,Bi),Xi) for Bi,Xi in zip(Bs,Xs)))


## runMulti with one dataset gives the same result as run (exact methods)
U1,S1,V1 = pyLOM.POD.run(Xs[0])
U2,S2,V2 = pyLOM.POD.runMulti(Xs[:1],1,method='padding')
pyLOM.pprint(0,'TSUITE pod_runmulti  =',np.abs(S1-S2).max()/S1[0],np.abs(np.abs(V1)-np.abs(V2[0])).max())
Dg = lowrank(npoints,nt,6,0.95)
a  = pyLOM.DMD.run(local(Dg),6,remove_mean=False)
c  = pyLOM.DMD.runMulti([local(Dg)],6,remove_mean=False,method='padding')
pa, pc = a[2]*a[3], c[2]*c[3][0] # Phi b does not depend on the phase of the eigenvectors
pyLOM.pprint(0,'TSUITE dmd_runmulti  =',np.abs((a[0]+1j*a[1])-(c[0]+1j*c[1])).max(),mpi_reduce(np.abs(pa-pc).max(),op='max',all=True)/mpi_reduce(np.abs(pa).max(),op='max',all=True))


## Coherent modes: one T2 score per POD mode
_,_,V = pyLOM.POD.run(Xs[0])
T2, T2lim, coh, ncoh = pyLOM.POD.coherent_modes(V[:8],time)
pyLOM.pprint(0,'TSUITE coherent      =',T2.shape[0],coh.shape[0]+ncoh.shape[0])


## LAMINE: the QR is updated block by block, alternating two files, and QR2POD
## recovers the POD of all the blocks so far
iiload = (2,1) # load file 2 (unused on the first call), save file 1
for ib in range(4):
	iiload = pyLOM.LAMINE.QR({'U':Xs[ib]},20,ptable,*iiload,basedir=OUTDIR)
Ul,Sl,Vl = pyLOM.LAMINE.QR2POD('U',ptable,iiload[0],basedir=OUTDIR)
S0 = np.linalg.svd(Jg,compute_uv=False)
pyLOM.pprint(0,'TSUITE lamine        =',Vl.shape[1],int(np.abs(Sl[:5]-S0[:5]).max()/S0[0] < 1e-2))



## Geometry: a curved surface of triangles, the same on every rank
ng  = 9
xg  = np.linspace(0.,1.,ng)
XX, YY = np.meshgrid(xg,2.*xg,indexing='ij')
xyzg = np.ascontiguousarray(np.c_[XX.ravel(),YY.ravel(),0.3*np.sin(3.*XX.ravel())*YY.ravel()])
I, J = np.meshgrid(np.arange(ng-1),np.arange(ng-1),indexing='ij')
na   = (I*ng+J).ravel()
cong = np.ascontiguousarray(np.r_[np.c_[na,na+ng,na+ng+1],np.c_[na,na+ng+1,na+1]],dtype=np.int32)
ncg  = cong.shape[0]
mesh = pyLOM.Mesh('UNSTRUCT',xyzg,cong,2*np.ones((ncg,),np.uint8),np.arange(ncg,dtype=np.int32),np.arange(ng*ng,dtype=np.int32),pyLOM.PartitionTable.new(1,ncg,ng*ng))
Ng   = mesh.normal
# Wall normals of the whole mesh: the same as cell by cell, unitary, in the cell plane and outwards
Wg   = mesh.wall_normal
Wc   = np.zeros_like(Wg)
nedge_ok = 0
for ic in range(ncg):
	edges, wn = pyLOM.math.wall_normals(cong[ic],np.ascontiguousarray(xyzg[cong[ic]]),np.ascontiguousarray(Ng[ic]))
	Wc[ic] = np.concatenate(wn)
	nedge_ok += sum(int(int(e[0]) == cong[ic,k] and int(e[1]) == cong[ic,(k+1)%3]) for k,e in enumerate(edges))
W3   = Wg.reshape(ncg,3,3)
mid  = 0.5*(xyzg[cong] + xyzg[np.roll(cong,-1,axis=1)]) - mesh.xyzc[:,None,:]
pyLOM.pprint(0,'TSUITE wall_normals  =',Wg.shape[0],Wg.shape[1],np.abs(Wg-Wc).max(),nedge_ok,
	np.abs(np.linalg.norm(W3,axis=2)-1.).max(),np.abs(np.einsum('ijk,ik->ij',W3,Ng)).max()/np.abs(Ng).max(),int(np.all(np.einsum('ijk,ijk->ij',mid,W3) > 0)))
# Edges, adjacency and coherence: flipped normals are turned back
edict = pyLOM.math.edge_to_cells(cong)
adj   = pyLOM.math.cell_adjacency(edict)
Nf    = Ng.copy()
Nf[np.random.default_rng(SEED).choice(ncg,ncg//4,replace=False)] *= -1
Nfix  = np.asarray(pyLOM.math.fix_normals_coherence(Nf,edict,adj,ncg))
side  = np.sign(np.einsum('ij,ij->i',Nfix,Ng))
# Two separate patches: the search from cell 0 only reaches the first one, which is already
# coherent; in the second one the internal cells point against the border cells, so the
# border and internal averages disagree and every normal is inverted
x2   = np.ascontiguousarray(np.r_[xyzg,xyzg+[2.,0.,0.]])
con2 = np.ascontiguousarray(np.r_[cong[:2],cong+ng*ng],dtype=np.int32)
N2   = np.asarray(pyLOM.math.normals(x2,con2)).copy()
ed2  = pyLOM.math.edge_to_cells(con2)
bor2 = set(next(iter(c)) for c in ed2.values() if len(c) == 1)
N2[[i for i in range(2,con2.shape[0]) if i not in bor2]] *= -1
N2fx = np.asarray(pyLOM.math.fix_normals_coherence(N2.copy(),ed2,pyLOM.math.cell_adjacency(ed2),con2.shape[0]))
pyLOM.pprint(0,'TSUITE geometry      =',len(edict),sum(len(v) for v in adj.values()),int(np.all(side == side[0])),int(np.array_equal(N2fx,-N2)))


pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
