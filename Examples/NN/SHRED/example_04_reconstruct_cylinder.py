#!/usr/bin/env python
#
# Example of the reconstruction of the flow from the POD coefficients predicted by SHRED.
# This example can be run in parallel with any number of processors.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Parameters
OUTDIR   = os.path.join('out','SHRED')         # Folder with the results of examples 01 to 03
DATAFILE = os.path.join(OUTDIR,'CYLINDER.h5') # written by example 01, with the training, validation and test masks
VARIABLE = 'VELOX'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X = d[VARIABLE]
t = d.get_variable('time')


## Load POD spatial modes and its energy computed with the training snapshots
# The partition table lets this script run with a different number of processors than example 01
PSI, S = pyLOM.POD.load(os.path.join(OUTDIR,'POD_trai_%s.h5' % VARIABLE), vars=['U','S'], ptable=d.partition_table)


## Load the predicted POD coefficients from SHRED
# Note, V could have a different type from PSI and S should the training happen in
# GPU and not in CPU. We thus ensure that the types agree before reconstructing
V = pyLOM.POD.load(os.path.join(OUTDIR,'POD_predicted_%s.h5' % VARIABLE), vars='V')[0].astype(PSI.dtype)


## Reconstruct the flow and readd the temporal mean of the training snapshots (SHRED was trained without)
X_POD  = pyLOM.POD.reconstruct(PSI,S,V)
mean   = pyLOM.math.temporal_mean(d.mask_field(VARIABLE,'training_time'))
X_PODm = pyLOM.math.subtract_mean(X_POD, -1*mean)


## Compute RMSE with original data
rmse = pyLOM.math.RMSE(X_PODm,X)
pyLOM.pprint(0,'RMSE = %e'%rmse)


## Dump reconstruction to ParaView
d.add_field('VELOR',1,X_PODm)
pyLOM.io.pv_writer(m,d,'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=['VELOX','VELOR'],fmt='vtkh5')


pyLOM.cr_info()
