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


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X = d.X(*VARIABLES)
# Split the snapshots into datasets, the columns must be contiguous for the compiled routines
bounds = np.cumsum([0]+PARAMS['splits'])
Xs     = [np.ascontiguousarray(X[:,i0:i1]) for i0,i1 in zip(bounds[:-1],bounds[1:])]


## Run POD
U,S,V = pyLOM.POD.runMulti(Xs,**PARAMS['run'])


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
# Orthonormality of the modes, U^T U = I
orth = np.abs(pyLOM.math.matmulp(pyLOM.math.transpose(Ur),Ur)-np.eye(NMODES)).max()
# Share of each mode in each dataset, |V_i|^2 by rows: it adds up to 1 over the datasets
share = np.array([np.sum(Vi[:NMODES]**2,axis=1) for Vi in V])


## Testsuite output
pyLOM.pprint(0,'TSUITE nsets  =',len(V),*[Vi.shape[1] for Vi in V])
pyLOM.pprint(0,'TSUITE S      =',S[:NMODES].min(),S[:NMODES].max(),S[:NMODES].mean())
pyLOM.pprint(0,'TSUITE RMSE   =',*rmse)
pyLOM.pprint(0,'TSUITE energy =',*ener)
pyLOM.pprint(0,'TSUITE orth   =',orth)
pyLOM.pprint(0,'TSUITE share  =',share.min(),share.max(),share.sum(axis=0).mean())


## Show and print timings
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
