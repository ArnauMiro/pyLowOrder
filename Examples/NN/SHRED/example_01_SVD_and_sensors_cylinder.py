#!/usr/bin/env python
#
# Example of POD to reduce dimensionality for SHRED architecture.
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
OUTDIR   = os.path.join('out','SHRED')        # shared by the four scripts
DATAFIL2 = os.path.join(OUTDIR,'CYLINDER.h5')
VARLIST  = ['VELOX', 'VORTI']
pyLOM.NN.create_results_folder(OUTDIR,verbose=False)


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
t = d.get_variable('time')
N = t.shape[0]


## Delete any variable that is not a scalar field
# Note that this workflow only applies to scalar field, thus any multi-component
# field should be split and deleted from the dataset
for f in list(d.fieldnames):
    if d.info(f)['ndim'] > 1: d.delete(f)


## Divide in training, validation and test and append mask to current dataset
tridx, vaidx, teidx = d.split_data('time', mode='reconstruct')
pyLOM.pprint(0, tridx.shape, vaidx.shape, teidx.shape, t.shape)
# Regenerate output datafile with the variable masks
m.save(DATAFIL2, nopartition=True, mode='w')
d.save(DATAFIL2, nopartition=True)


## Extract sensors
# Generate random sensors
nsens  = 20     # Number of sensors
x0, x1 = 0.5, 8 # Bounds at the X axis of the region where the sensor will be located
y0, y1 = -1, 1  # Bounds at the Y axis of the region where the sensor will be located
bounds = np.array([x0,x1,y0,y1])
dsens  = d.select_random_sensors(nsens, bounds, VARLIST)
# Save the sensor dataset
dsens.save(os.path.join(OUTDIR,'sensors.h5'), nopartition=True, mode='w')


## Compute POD separately for each variable in order to reduce memory usage during the SVD. POD is computed only for the training dataset. Validation and test are projected to the POD modes
for var in VARLIST:
    ## Fetch training dataset and compute POD
    Xtrai   = d.mask_field(var, tridx)
    mean    = pyLOM.math.temporal_mean(Xtrai) # training mean, also removed from the validation and test snapshots
    PSI,S,V = pyLOM.POD.run(Xtrai,remove_mean=True,method='randomized',r=8,q=3)
    ## Save POD modes for training of each variable
    pyLOM.POD.save(os.path.join(OUTDIR,'POD_trai_%s.h5'%var),PSI,S,V,d.partition_table,nvars=1,pointData=d.point)
    ## Fetch validation dataset and project POD modes
    Xvali   = pyLOM.math.subtract_mean(d.mask_field(var, vaidx), mean)
    proj    = pyLOM.math.matmulp(pyLOM.math.transpose(PSI), Xvali)
    Vvali   = pyLOM.math.matmul(pyLOM.math.diag(1/S), proj)
    ## Save POD projection of validation data of each variable
    pyLOM.POD.save(os.path.join(OUTDIR,'POD_vali_%s.h5'%var),None,None,Vvali,d.partition_table,nvars=1,pointData=d.point)
    ## Fetch test dataset and project POD modes
    Xtest   = pyLOM.math.subtract_mean(d.mask_field(var, teidx), mean)
    proj    = pyLOM.math.matmulp(pyLOM.math.transpose(PSI), Xtest)
    Vtest   = pyLOM.math.matmul(pyLOM.math.diag(1/S), proj)
    ## Save POD projection of test data of each variable
    pyLOM.POD.save(os.path.join(OUTDIR,'POD_test_%s.h5'%var),None,None,Vtest,d.partition_table,nvars=1,pointData=d.point)


pyLOM.cr_info()
