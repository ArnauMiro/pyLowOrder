#!/usr/bin/env python
#
# Example of POD of the flow past a square cylinder (Tensor Re 280).
#
# Last revision: 14/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM

pyLOM.gpu_device(gpu_per_node=4) # Detect GPU configuration


## Parameters
DATAFILE = os.path.join('DATA','Tensor_re280.h5') # set the path to Tensor_re280.h5
VARIABLE = 'VELOC'
OUTDIR   = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X = d[VARIABLE]
t = d.get_variable('time')


## Run POD
PSI,S,V = pyLOM.POD.run(X,remove_mean=True) # PSI are POD modes
# Truncate according to a residual
PSI,S,V = pyLOM.POD.truncate(PSI,S,V,r=5e-3)
# Save the results
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.POD.save(os.path.join(OUTDIR,'POD_T280.h5'),PSI,S,V,d.partition_table,nvars=3,pointData=d.point)
# Reconstruct the flow and add back the temporal mean removed by POD.run
X_POD  = pyLOM.POD.reconstruct(PSI,S,V)
X_POD += pyLOM.math.temporal_mean(X)[:,None]
pyLOM.pprint(0,'RMSE = %e, energy = %f'%(pyLOM.math.RMSE(X_POD,X),pyLOM.math.energy(X,X_POD)))


## Dump to ParaView
# Spatial modes
MODES = [1,2,3,4]
d.add_field('MODES_U',len(MODES),pyLOM.POD.extract_modes(PSI,1,len(d),modes=MODES))
d.add_field('MODES_V',len(MODES),pyLOM.POD.extract_modes(PSI,2,len(d),modes=MODES))
d.add_field('MODES_W',len(MODES),pyLOM.POD.extract_modes(PSI,3,len(d),modes=MODES))
pyLOM.io.pv_writer(m,d.to_cpu(['MODES_U','MODES_V','MODES_W']),'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_U','MODES_V','MODES_W'],fmt='vtkh5')
# Reconstructed flow
d.add_field('VELOR',3,X_POD)
pyLOM.io.pv_writer(m,d.to_cpu([VARIABLE,'VELOR']),'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=[VARIABLE,'VELOR'],fmt='vtkh5')


## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	pyLOM.POD.plotResidual(S)
	_,ax = pyLOM.POD.plotMode(V,t,modes=[1,3])
	for a in ax: a[1].set_xlim([0,0.5])
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.POD.plotSnapshot(m,d,vars=['MODES_U'],component=0,cmap='seismic')
	pyLOM.POD.plotSnapshot(m,d,vars=['VELOR'],instant=0,component=0,cmap='jet')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
