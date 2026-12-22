#!/usr/bin/env python
#
# Example of DMD of several datasets (DMD.runMulti) of the flow past a cylinder.
#
# The snapshots are split into three datasets with gaps between them, as three
# runs of the same flow would be. The snapshot pairs are taken inside each
# dataset, never across a gap. The datasets share the eigenvalues and the modes,
# and each one gets its own amplitudes, which also forecast the missing snapshots.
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
m  = pyLOM.Mesh.load(DATAFILE)
d  = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X  = d[VARIABLE]
t  = d.get_variable('time')
dt = t[1] - t[0]
# Split the snapshots into the datasets (the columns must be contiguous for the compiled routines)
Xs = [pyLOM.utils.ascontiguousarray(X[:,i0:i1]) for i0,i1 in BOUNDS]


## Run DMD of the datasets together
# The mean is kept: it becomes the mode of zero frequency.
# With an exact method ('padding' or 'gram') r truncates as in DMD.run (here a residual);
# with a randomized method it is the number of modes.
muReal,muImag,Phi,bJov = pyLOM.DMD.runMulti(Xs,1e-6,remove_mean=False,method='padding')
pyLOM.pprint(0,'Modes:',muReal.shape[0])
# Compute frequency and damping ratio of the modes
delta,omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)
# Reconstruct each dataset from its own amplitudes, and forecast the gap after it.
# The time counts steps from the first snapshot of each dataset
X_DMD = X.copy()
for ii,((i0,i1),bi) in enumerate(zip(BOUNDS,bJov)):
	i2    = BOUNDS[ii+1][0] if ii+1 < len(BOUNDS) else i1 # end of the gap after the dataset
	Xf    = pyLOM.DMD.forecast(Phi,muReal,muImag,bi,np.arange(i2-i0,dtype=np.double))
	X_DMD[:,i0:i2] = Xf
	pyLOM.pprint(0,'Dataset %d: RMSE = %e'%(ii,pyLOM.math.RMSE(pyLOM.utils.ascontiguousarray(Xf[:,:i1-i0]),Xs[ii])))
	if i2 > i1:
		pyLOM.pprint(0,'Gap %d (snapshots %d to %d): RMSE = %e'%(ii,i1,i2-1,pyLOM.math.RMSE(pyLOM.utils.ascontiguousarray(Xf[:,i1-i0:]),pyLOM.utils.ascontiguousarray(X[:,i1:i2]))))


## Dump to ParaView
# Spatial modes (real and imaginary parts)
MODES = [1,2,4,6]
d.add_field('MODES_U_REAL',len(MODES),pyLOM.DMD.extract_modes(Phi,1,len(d),real=True,modes=MODES))
d.add_field('MODES_U_IMAG',len(MODES),pyLOM.DMD.extract_modes(Phi,1,len(d),real=False,modes=MODES))
pyLOM.io.pv_writer(m,d.to_cpu(['MODES_U_REAL','MODES_U_IMAG']),'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_U_REAL','MODES_U_IMAG'],fmt='vtkh5')
# Data and DMD flow (datasets reconstructed and gaps forecast)
d.add_field('VELOF',2,X_DMD)
pyLOM.io.pv_writer(m,d.to_cpu([VARIABLE,'VELOF']),'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=[VARIABLE,'VELOF'],fmt='vtkh5')


## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	pyLOM.DMD.ritzSpectrum(muReal,muImag)               # Ritz spectrum
	pyLOM.DMD.dampingFrequency(omega,delta)             # Damping ratio vs frequency
	for bi in bJov:                                     # Amplitude vs frequency of each dataset
		pyLOM.DMD.amplitudeFrequency(omega,bi,norm=True)
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.DMD.plotMode(Phi,omega,m,d,1,pointData=d.point,modes=[2,4],cpos='xy')
	pyLOM.DMD.plotSnapshot(m,d,vars=['VELOF'],instant=BOUNDS[0][1],component=0,cmap='jet',cpos='xy') # first missing snapshot


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
