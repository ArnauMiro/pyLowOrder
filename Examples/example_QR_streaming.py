#!/usr/bin/env python
#
# Example of a streaming randomized QR factorization: the snapshots are
# factorized in batches, as they would arrive during a simulation.
#
# Last revision: 16/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Parameters
DATAFILE = os.path.join('DATA','CYLINDER.h5') # set the path to CYLINDER.h5
VARIABLE = 'VELOC'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
U = d[VARIABLE]
t = d.get_variable('time')


## Set up parameters
nbatches  = 4
nt        = t.shape[0]
batchsize = int(np.floor(nt/nbatches))
nmod      = 4
q         = 1
# Batch bounds; the last batch also takes the remaining snapshots
bounds    = [ii*batchsize for ii in range(nbatches)] + [nt]


## Initialize the QB with the first batch
X        = U[:,bounds[0]:bounds[1]].copy() # the columns must be contiguous for the compiled routines
Q1,B1    = pyLOM.math.init_qr_streaming(X, nmod, q)
Xr       = pyLOM.math.matmul(Q1,B1)
Ek       = pyLOM.math.energy(Xr,X)
pyLOM.pprint(0, 'Partial energy recovered', Ek, flush=True)


## Iterate over the rest of batches
for ii in range(1,nbatches):
	X        = U[:,bounds[ii]:bounds[ii+1]].copy()
	Q1,B1    = pyLOM.math.update_qr_streaming(X,Q1,B1,nmod,q)
	Xr       = pyLOM.math.matmul(Q1,B1[:,-X.shape[1]:].copy())
	Ek       = pyLOM.math.energy(Xr,X)
	pyLOM.pprint(0, ii, 'Partial energy recovered', Ek, flush=True)
pyLOM.pprint(0, 'Snapshots factorized:', B1.shape[1], 'of', nt, flush=True)


pyLOM.cr_info()
