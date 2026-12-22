#!/usr/bin/env python
#
# Example of POD of several datasets (POD.runMulti) of the flow past a cylinder.
#
# The snapshots are split into three datasets with gaps between them, as three
# runs of the same flow would be. The modes are common to all the datasets and
# each dataset gets its own temporal coefficients.
#
# Last revision: 15/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM

pyLOM.gpu_device(gpu_per_node=4) # Detect GPU configuration


## Parameters
DATAFILE = os.path.join('DATA','CYLINDER.h5') # set the path to CYLINDER.h5
VARIABLE = 'VELOC'
BOUNDS   = [(0,50),(60,110),(120,151)] # first and last+1 snapshot of each dataset
OUTDIR   = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X = d[VARIABLE]
t = d.get_variable('time')
# Split the snapshots into the datasets (the columns must be contiguous for the compiled routines)
Xs = [pyLOM.utils.ascontiguousarray(X[:,i0:i1]) for i0,i1 in BOUNDS]
ts = [t[i0:i1] for i0,i1 in BOUNDS]


## Run POD of the datasets together
# 'gram' is exact and returns every mode; the randomized methods ('randomized', the default,
# 'streaming' and 'common' with qr='randomized') only compute the first r modes.
# Each dataset removes its own mean (mean='dataset'); mean='global' removes one mean.
PSI,S,V = pyLOM.POD.runMulti(Xs,10,remove_mean=True,method='gram') # PSI are POD modes
# Truncate according to a residual: the number of modes only depends on S,
# so every dataset keeps the same modes
PSI,S,_ = pyLOM.POD.truncate(PSI,S,V[0],r=5e-3)
V       = [Vi[:S.shape[0]] for Vi in V]
pyLOM.pprint(0,'Modes kept:',S.shape[0])
# Save the results: the temporal coefficients are stored together, one dataset after another
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.POD.save(os.path.join(OUTDIR,'POD_cylinder_multi.h5'),PSI,S,np.hstack([pyLOM.utils.gpu_to_cpu(Vi) for Vi in V]),d.partition_table,nvars=2,pointData=d.point)
# Reconstruct each dataset with the common modes and add back its mean;
# the reconstructions are stored one dataset after another
idx   = pyLOM.utils.cpu_to_gpu(np.concatenate([np.arange(i0,i1) for i0,i1 in BOUNDS]))
X_POD = pyLOM.utils.ascontiguousarray(X[:,idx])
i0    = 0
for ii,(Xi,Vi) in enumerate(zip(Xs,V)):
	Xr  = pyLOM.POD.reconstruct(PSI,S,Vi)
	Xr += pyLOM.math.temporal_mean(Xi)[:,None]
	pyLOM.pprint(0,'Dataset %d: RMSE = %e, energy = %f'%(ii,pyLOM.math.RMSE(Xr,Xi),pyLOM.math.energy(Xi,Xr)))
	X_POD[:,i0:i0+Xi.shape[1]] = Xr
	i0 += Xi.shape[1]


## Dump to ParaView
# Spatial modes
MODES = [1,2,3,4]
d.add_field('MODES_U',len(MODES),pyLOM.POD.extract_modes(PSI,1,len(d),modes=MODES))
d.add_field('MODES_V',len(MODES),pyLOM.POD.extract_modes(PSI,2,len(d),modes=MODES))
pyLOM.io.pv_writer(m,d.to_cpu(['MODES_U','MODES_V']),'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_U','MODES_V'],fmt='vtkh5')
# Reconstructed flow of the datasets, one after another, at their own instants
d.add_field('VELOR',2,X_POD)
pyLOM.io.pv_writer(m,d.to_cpu(['VELOR']),'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(X_POD.shape[1],dtype=np.int32),times=np.concatenate(ts),vars=['VELOR'],fmt='vtkh5')


## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	pyLOM.POD.plotResidual(S)
	for Vi,ti in zip(V,ts): # temporal coefficients of each dataset
		pyLOM.POD.plotMode(Vi,ti,modes=[1,2])
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.POD.plotSnapshot(m,d,vars=['MODES_U'],component=0,cmap='seismic',cpos='xy')
	pyLOM.POD.plotSnapshot(m,d,vars=['VELOR'],instant=0,component=0,cmap='jet',cpos='xy')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
