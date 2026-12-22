#!/usr/bin/env python
#
# Example of GAVI-SHRED, step 4: reconstruction of the flow from the predicted R.
# This example can be run in parallel with any number of processors.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM, pyLOM.NN


## Parameters
OUTDIR   = os.path.join('out','GAVI_SHRED')
DATAFILE = os.path.join(OUTDIR,'CYLINDER.h5') # written by example 01, with the training, validation and test masks
VARLIST  = ['VELOX','VELOY']


## Data loading
m     = pyLOM.Mesh.load(DATAFILE)
d     = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
t     = d.get_variable('time')
teidx = d.get_variable('test_time')


## Reconstruct each variable and add back the temporal mean of the training snapshots
for var in VARLIST:
    # The partition table lets this script run with a different number of processors than example 01
    Q    = pyLOM.NN.GAVI.load(os.path.join(OUTDIR,'QR_%s.h5'%var),vars=['Q'],ptable=d.partition_table)[0]
    R    = pyLOM.NN.GAVI.load(os.path.join(OUTDIR,'R_predicted_%s.h5'%var),vars=['B'])[0].astype(Q.dtype)
    mean = pyLOM.math.temporal_mean(d.mask_field(var,'training_time'))
    Xrec = pyLOM.math.subtract_mean(pyLOM.math.matmul(Q,R),-1*mean)
    rmse = pyLOM.math.RMSE(d.mask_field(var,teidx),Xrec[:,teidx].copy())
    pyLOM.pprint(0,'%s: test RMSE = %e' % (var,rmse))
    d.add_field('%s_R'%var,1,Xrec)


## Dump to ParaView
VARS = VARLIST + ['%s_R'%var for var in VARLIST]
pyLOM.io.pv_writer(m,d,'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=VARS,fmt='vtkh5')


pyLOM.cr_info()
