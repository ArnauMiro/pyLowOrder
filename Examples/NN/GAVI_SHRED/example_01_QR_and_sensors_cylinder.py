#!/usr/bin/env python
#
# Example of GAVI-SHRED, step 1: split of the snapshots, sensors and randomized QR.
# This example can be run in parallel with any number of processors.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM, pyLOM.NN


## Parameters
DATAFILE = os.path.join('DATA','CYLINDER.h5') # set the path to CYLINDER.h5
VARLIST  = ['VELOX','VELOY']                  # Components of the velocity, in the order they are interleaved in VELOC
SENSVAR  = 'VELOX'                            # Variable measured by the sensors
OUTDIR   = os.path.join('out','GAVI_SHRED')
SEED     = 42                                 # Seed of the split, the sensors and the QR, -1 for a random one


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
# This workflow uses scalar fields: split the velocity in its components and delete the rest
X = d['VELOC']
for ivar, var in enumerate(VARLIST):
    d.add_field(var,1,X[ivar::len(VARLIST)].copy())
for f in list(d.fieldnames):
    if f not in VARLIST: d.delete(f)


## Divide in training, validation and test, and save the dataset with the masks
tridx, vaidx, teidx = d.split_data('time',mode='reconstruct',seed=SEED)
pyLOM.pprint(0,'Snapshots: %i training, %i validation, %i test' % (len(tridx),len(vaidx),len(teidx)))
pyLOM.NN.create_results_folder(OUTDIR,verbose=False)
m.save(os.path.join(OUTDIR,'CYLINDER.h5'),nopartition=True,mode='w')
d.save(os.path.join(OUTDIR,'CYLINDER.h5'),nopartition=True)


## Random sensors in the wake
nsens  = 20
bounds = np.array([0.5,8.,-1.,1.]) # xmin, xmax, ymin, ymax
dsens  = d.select_random_sensors(nsens,bounds,[SENSVAR],seed=SEED)
dsens.save(os.path.join(OUTDIR,'sensors.h5'),nopartition=True,mode='w')


## Randomized QR of the training snapshots of each variable
nmod = 8*(len(tridx)//8) # The autoencoder needs a multiple of 2**nlayers modes, 8 by default
for var in VARLIST:
    Xtrai = d.mask_field(var,tridx)
    mean  = pyLOM.math.temporal_mean(Xtrai) # training mean, also removed from the validation and test snapshots
    Q, _  = pyLOM.NN.GAVI.QR(Xtrai,nmod,q=1,seed=SEED)
    # R of all the snapshots, their projection on Q
    R     = pyLOM.math.matmulp(pyLOM.math.transpose(Q),pyLOM.math.subtract_mean(d[var],mean))
    pyLOM.NN.GAVI.save(os.path.join(OUTDIR,'QR_%s.h5'%var),Q,R,d.partition_table,pointData=d.point)


pyLOM.cr_info()
