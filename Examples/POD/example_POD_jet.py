#!/usr/bin/env python
#
# Example of POD of the pressure of a jet.
#
# Last revision: 14/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM

pyLOM.gpu_device(gpu_per_node=4) # Detect GPU configuration


## Parameters
DATAFILE = os.path.join('DATA','jetLES.h5') # set the path to jetLES.h5
VARIABLE = 'PRESS'
OUTDIR   = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
# Every tenth snapshot (the columns must be contiguous for the compiled routines)
X = d[VARIABLE][:,::10].copy()
t = d.get_variable('time')[::10].copy()


## Run POD
PSI,S,V = pyLOM.POD.run(X,remove_mean=True) # PSI are POD modes
# Truncate according to a residual
PSI,S,V = pyLOM.POD.truncate(PSI,S,V,r=1e-1)
# Save the results
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.POD.save(os.path.join(OUTDIR,'POD_jet.h5'),PSI,S,V,d.partition_table,nvars=1,pointData=d.point)
# Reconstruct the flow and add back the temporal mean removed by POD.run
X_POD  = pyLOM.POD.reconstruct(PSI,S,V)
X_POD += pyLOM.math.temporal_mean(X)[:,None]
pyLOM.pprint(0,'RMSE = %e, energy = %f'%(pyLOM.math.RMSE(X_POD,X),pyLOM.math.energy(X,X_POD)))


## Dump to ParaView
# Spatial modes
MODES = [1,2,3,4]
d.add_field('MODES_P',len(MODES),pyLOM.POD.extract_modes(PSI,1,len(d),modes=MODES))
pyLOM.io.pv_writer(m,d.to_cpu(['MODES_P']),'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_P'],fmt='vtkh5')
# Reconstructed flow
d.add_field('PRESR',1,X_POD)
pyLOM.io.pv_writer(m,d.to_cpu([VARIABLE,'PRESR']),'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=[VARIABLE,'PRESR'],fmt='vtkh5')


## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	pyLOM.POD.plotResidual(S)
	pyLOM.POD.plotMode(V,t,modes=[1,2,3,4],scale_freq=2.56)
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.POD.plotSnapshot(m,d,vars=['MODES_P'],component=0,cmap='seismic',cpos='xy')
	pyLOM.POD.plotSnapshot(m,d,vars=['PRESR'],instant=0,component=0,cmap='jet',cpos='xy')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
