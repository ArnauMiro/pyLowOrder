#!/usr/bin/env python
#
# PYLOM Testsuite POD of several datasets (POD.runMulti)
# The snapshots of one case are split in time into datasets of
# different lengths, which share the mesh.
# All the outputs are independent of the sign of the modes.
#
# Last revision: 01/12/2026
from __future__ import print_function, division

import sys, json, numpy as np
import pyLOM


## Parameters
DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
PARAMS    = json.loads(str(sys.argv[4]).replace("'",'"').lower())
NMODES    = PARAMS['nmodes'] # modes used for the reconstruction
DTYPE     = np.dtype(PARAMS.get('dtype','float64')) # precision of the data and of every input


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X = d.X(*VARIABLES,dtype=DTYPE)
# Inner product weight W: a weight per point from its coordinates (cell centers
# for cell data), repeated for the stacked variables, so that it does not depend on the partition
W = None
if PARAMS.get('weights',False):
	xyz = m.xyz if d.point else m.xyzc
	W   = np.repeat(1. + np.sum(xyz**2,axis=1), X.shape[0]//max(xyz.shape[0],1)).astype(DTYPE)
# Split the snapshots into datasets, the columns must be contiguous for the compiled routines
bounds = np.cumsum([0]+PARAMS['splits'])
Xs     = [np.ascontiguousarray(X[:,i0:i1]) for i0,i1 in zip(bounds[:-1],bounds[1:])]


## Run POD
U,S,V = pyLOM.POD.runMulti(Xs,W=W,**PARAMS['run'])


## Reconstruct every dataset with the first NMODES modes
# The data the modes describe: without the mean of each dataset, of all the snapshots, or as it is
if PARAMS['run'].get('remove_mean',True):
	if PARAMS['run'].get('mean','dataset') == 'dataset':
		means = [pyLOM.math.temporal_mean(Xi) for Xi in Xs]
	else:
		means = [pyLOM.math.temporal_mean(X)]*len(Xs)
	Ys = [pyLOM.math.subtract_mean(Xi,mi) for Xi,mi in zip(Xs,means)]
else:
	Ys = Xs
Ur = np.ascontiguousarray(U[:,:NMODES])
recs = [pyLOM.math.matmul(Ur,np.ascontiguousarray(S[:NMODES,None]*Vi[:NMODES])) for Vi in V]
rmse = [pyLOM.math.RMSE(rec,Yi) for rec,Yi in zip(recs,Ys)]
ener = [pyLOM.math.energy(Yi,rec) for rec,Yi in zip(recs,Ys)]
# Orthonormality of the modes, U^T U = I, or U^T W U = I with an inner product weight
WUr  = Ur if W is None else np.ascontiguousarray(W[:,None]*Ur)
orth = np.abs(pyLOM.math.matmulp(pyLOM.math.transpose(Ur),WUr)-np.eye(NMODES,dtype=DTYPE)).max()
# Share of each mode in each dataset, |V_i|^2 by rows: it adds up to 1 over the datasets
share = np.array([np.sum(Vi[:NMODES]**2,axis=1) for Vi in V])


## Testsuite output
pyLOM.pprint(0,'TSUITE nsets  =',len(V),*[Vi.shape[1] for Vi in V])
pyLOM.pprint(0,'TSUITE S      =',S[:NMODES].min(),S[:NMODES].max(),S[:NMODES].mean())
pyLOM.pprint(0,'TSUITE RMSE   =',*rmse)
pyLOM.pprint(0,'TSUITE energy =',*ener)
pyLOM.pprint(0,'TSUITE orth   =',orth)
pyLOM.pprint(0,'TSUITE share  =',share.min(),share.max(),share.sum(axis=0).mean())
pyLOM.pprint(0,'TSUITE bits   =',*[np.finfo(a.dtype).bits for a in (U,S,V[0],recs[0])])


## Show and print timings
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
