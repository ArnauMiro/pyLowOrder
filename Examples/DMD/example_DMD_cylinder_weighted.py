#!/usr/bin/env python
#
# Example of DMD of the flow past a cylinder with a weighted inner product: the first
# snapshots train the DMD and the rest are forecast.
#
# Last revision: 14/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM

pyLOM.gpu_device(gpu_per_node=4) # Detect GPU configuration


## Parameters
DATAFILE = os.path.join('DATA','CYLINDER.h5') # set the path to CYLINDER.h5
VARIABLE = 'VELOC'
NTRAIN   = 100 # training snapshots, the rest are forecast
OUTDIR   = 'out'


## Data loading
m  = pyLOM.Mesh.load(DATAFILE)
d  = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X  = d[VARIABLE]
t  = d.get_variable('time')
dt = t[1] - t[0]
# Training snapshots (the columns must be contiguous for the compiled routines)
Y  = X[:,:NTRAIN].copy()


## Inner product weight W: one value per row of X, distributed as the rows. A
## weight per cell from its position (1 + |x|^2, as in the testsuite) gives more
## importance to the far wake; on a non uniform mesh the cell volume is the usual
## choice. Each value is repeated for the components interleaved in the rows
xyzc = pyLOM.utils.cpu_to_gpu(m.xyzc) # on the GPU with the data, if available
W    = (1. + (xyzc**2).sum(axis=1)).repeat(X.shape[0]//xyzc.shape[0]).astype(X.dtype)


## Run DMD
# The mean is kept: it becomes the mode of zero frequency (removing it reduces DMD to a temporal DFT)
# The POD basis of the DMD is computed in the weighted inner product
muReal,muImag,Phi,bJov = pyLOM.DMD.run(Y,1e-3,remove_mean=False,W=W)
# Compute frequency and damping ratio of the modes
delta,omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)
# Save the results
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.DMD.save(os.path.join(OUTDIR,'DMD_cylinder_weighted.h5'),muReal,muImag,Phi,bJov,d.partition_table,nvars=2,pointData=d.point)
# Reconstruct the training snapshots and forecast the rest; the time counts steps from the first snapshot
X_DMD = pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,np.arange(t.shape[0],dtype=np.double))
pyLOM.pprint(0,'RMSE training = %e, forecast = %e'%(pyLOM.math.RMSE(X_DMD[:,:NTRAIN].copy(),Y),pyLOM.math.RMSE(X_DMD[:,NTRAIN:].copy(),X[:,NTRAIN:].copy())))

## Dump to ParaView
# Spatial modes (real and imaginary parts)
MODES = [1,2,4,6]
d.add_field('MODES_U_REAL',len(MODES),pyLOM.DMD.extract_modes(Phi,1,len(d),real=True,modes=MODES))
d.add_field('MODES_U_IMAG',len(MODES),pyLOM.DMD.extract_modes(Phi,1,len(d),real=False,modes=MODES))
pyLOM.io.pv_writer(m,d.to_cpu(['MODES_U_REAL','MODES_U_IMAG']),'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_U_REAL','MODES_U_IMAG'],fmt='vtkh5')
# Data and DMD (reconstruction and forecast) flow
d.add_field('VELOF',2,X_DMD)
pyLOM.io.pv_writer(m,d.to_cpu([VARIABLE,'VELOF']),'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=[VARIABLE,'VELOF'],fmt='vtkh5')

## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	pyLOM.DMD.ritzSpectrum(muReal,muImag)               # Ritz spectrum
	pyLOM.DMD.amplitudeFrequency(omega,bJov,norm=True)  # Amplitude vs frequency
	pyLOM.DMD.dampingFrequency(omega,delta)             # Damping ratio vs frequency
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.DMD.plotMode(Phi,omega,m,d,1,pointData=d.point,modes=[2,4],cpos='xy')
	pyLOM.DMD.plotSnapshot(m,d,vars=['VELOF'],instant=t.shape[0]-1,component=0,cmap='jet',cpos='xy')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
