#!/usr/bin/env python
#
# PYLOM Testsuite DMD of several datasets (DMD.runMulti)
# The snapshots of one case are split in time into datasets of
# different lengths, which share the mesh and the time step.
# All the outputs are independent of the phase of the modes.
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
DTYPE     = np.dtype(PARAMS.get('dtype','float64')) # precision of the data and of every input


## Data loading
m  = pyLOM.Mesh.load(DATAFILE)
d  = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X  = d.X(*VARIABLES,dtype=DTYPE)
t  = d.get_variable('time').astype(DTYPE)
dt = t[1] - t[0]
# Inner product weight W: a weight per point from its coordinates (cell centers
# for cell data), repeated for the stacked variables, so that it does not depend on the partition
W = None
if PARAMS.get('weights',False):
	xyz = m.xyz if d.point else m.xyzc
	W   = np.repeat(1. + np.sum(xyz**2,axis=1), X.shape[0]//max(xyz.shape[0],1)).astype(DTYPE)
# Split the snapshots into datasets, the columns must be contiguous for the compiled routines
bounds = np.cumsum([0]+PARAMS['splits'])
Xs     = [np.ascontiguousarray(X[:,i0:i1]) for i0,i1 in zip(bounds[:-1],bounds[1:])]


## Run DMD
muReal,muImag,Phi,bJov = pyLOM.DMD.runMulti(Xs,W=W,**PARAMS['run'])
delta, omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)


## Reconstruct every dataset from its own amplitudes
# The Vandermonde matrix takes the powers of the eigenvalues, so the time goes in steps
recs = [pyLOM.DMD.reconstruction_jovanovic(Phi,muReal,muImag,np.arange(Xi.shape[1],dtype=X.dtype),bi) for Xi,bi in zip(Xs,bJov)]
rmse = [pyLOM.math.RMSE(np.ascontiguousarray(rec),Xi) for rec,Xi in zip(recs,Xs)]
# Amplitude of each mode over all the datasets, as runMulti orders them
amp  = np.sqrt(sum(np.abs(bi)**2 for bi in bJov))


## Testsuite output
pyLOM.pprint(0,'TSUITE nsets  =',len(bJov),*[bi.shape[0] for bi in bJov])
pyLOM.pprint(0,'TSUITE muReal =',muReal.min(),muReal.max(),muReal.mean())
pyLOM.pprint(0,'TSUITE muImag =',muImag.min(),muImag.max(),np.abs(muImag).mean())
pyLOM.pprint(0,'TSUITE delta  =',delta.min(),delta.max(),delta.mean())
pyLOM.pprint(0,'TSUITE omega  =',omega.min(),omega.max(),np.abs(omega).mean())
pyLOM.pprint(0,'TSUITE amp    =',amp.min(),amp.max(),amp.mean())
pyLOM.pprint(0,'TSUITE absPhi =',pyLOM.utils.mpi_reduce(np.abs(Phi).min(),op='min',all=True),pyLOM.utils.mpi_reduce(np.abs(Phi).max(),op='max',all=True))
pyLOM.pprint(0,'TSUITE RMSE   =',*rmse)
pyLOM.pprint(0,'TSUITE bits   =',*[np.finfo(a.dtype).bits for a in (muReal,Phi,bJov[0],delta,recs[0])])


## Show and print timings
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
