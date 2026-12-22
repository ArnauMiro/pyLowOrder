#!/usr/bin/env python
#
# Example of DMD of the pressure of a jet: the first snapshots train the DMD and the next ones are forecast.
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
NTRAIN   = 100 # training snapshots
NFORE    = 100 # forecast snapshots
OUTDIR   = 'out'


## Data loading
m  = pyLOM.Mesh.load(DATAFILE)
d  = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
# Every tenth snapshot (the columns must be contiguous for the compiled routines)
X  = d[VARIABLE][:,::10].copy()
t  = d.get_variable('time')[::10].copy()
dt = t[1] - t[0]
# Training and forecast snapshots
Y  = X[:,:NTRAIN].copy()
XF = X[:,NTRAIN:NTRAIN+NFORE].copy()
t  = t[:NTRAIN+NFORE]

## Run DMD
# The mean is kept: it becomes the mode of zero frequency (removing it reduces DMD to a temporal DFT)
muReal,muImag,Phi,bJov = pyLOM.DMD.run(Y,1e-6,remove_mean=False)
# Compute frequency and damping ratio of the modes
delta,omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)
# Save the results
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.DMD.save(os.path.join(OUTDIR,'DMD_jet.h5'),muReal,muImag,Phi,bJov,d.partition_table,nvars=1,pointData=d.point)
# Reconstruct the training snapshots and forecast the next ones; the time counts steps from the first snapshot
# (the forecast of a turbulent flow degrades with time)
X_DMD = pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,np.arange(t.shape[0],dtype=np.double))
pyLOM.pprint(0,'RMSE training = %e, forecast = %e'%(pyLOM.math.RMSE(X_DMD[:,:NTRAIN].copy(),Y),pyLOM.math.RMSE(X_DMD[:,NTRAIN:].copy(),XF)))

## Dump to ParaView
# Spatial modes (real and imaginary parts)
MODES = [1,2,4,6]
d.add_field('MODES_P_REAL',len(MODES),pyLOM.DMD.extract_modes(Phi,1,len(d),real=True,modes=MODES))
d.add_field('MODES_P_IMAG',len(MODES),pyLOM.DMD.extract_modes(Phi,1,len(d),real=False,modes=MODES))
pyLOM.io.pv_writer(m,d.to_cpu(['MODES_P_REAL','MODES_P_IMAG']),'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_P_REAL','MODES_P_IMAG'],fmt='vtkh5')
# Data and DMD (reconstruction and forecast) flow at the same instants
d.add_field('PRESD',1,X[:,:t.shape[0]].copy())
d.add_field('PRESF',1,X_DMD)
pyLOM.io.pv_writer(m,d.to_cpu(['PRESD','PRESF']),'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=['PRESD','PRESF'],fmt='vtkh5')

## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	pyLOM.DMD.ritzSpectrum(muReal,muImag)               # Ritz spectrum
	pyLOM.DMD.amplitudeFrequency(omega,bJov,norm=True)  # Amplitude vs frequency
	pyLOM.DMD.dampingFrequency(omega,delta)             # Damping ratio vs frequency
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.DMD.plotMode(Phi,omega,m,d,1,pointData=d.point,modes=[2,4],cpos='xy')
	pyLOM.DMD.plotSnapshot(m,d,vars=['PRESF'],instant=t.shape[0]-1,component=0,cmap='jet',cpos='xy')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
