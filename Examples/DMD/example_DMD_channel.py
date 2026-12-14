#!/usr/bin/env python
#
# Example of DMD of the streamwise velocity of a channel flow, extrapolated
# beyond the last snapshot.
#
# Last revision: 14/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Parameters
DATAFILE = os.path.join('DATA','CHANNEL.h5') # set the path to CHANNEL.h5
VARIABLE = 'VELOX'
NFORE    = 100 # instants extrapolated after the last snapshot
OUTDIR   = 'out'


## Data loading
m  = pyLOM.Mesh.load(DATAFILE)
d  = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X  = d[VARIABLE]
t  = d.get_variable('time')
dt = t[1] - t[0]


## Run DMD
# The mean is kept: it becomes the mode of zero frequency (removing it reduces DMD to a temporal DFT)
muReal,muImag,Phi,bJov = pyLOM.DMD.run(X,1e-6,remove_mean=False)
# Compute frequency and damping ratio of the modes
delta,omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)
# Save the results
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.DMD.save(os.path.join(OUTDIR,'DMD_channel.h5'),muReal,muImag,Phi,bJov,d.partition_table,nvars=1,pointData=d.point)
# Reconstruct the snapshots; the time counts steps from the first snapshot
X_DMD = pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,np.arange(t.shape[0],dtype=np.double))
pyLOM.pprint(0,'RMSE = %e'%pyLOM.math.RMSE(X_DMD,X))


## Plots, saved to files
if pyLOM.utils.is_rank_or_serial(root=0):
	fig,_ = pyLOM.DMD.ritzSpectrum(muReal,muImag)               # Ritz spectrum
	fig.savefig(os.path.join(OUTDIR,'ritzSpectrum.png'),dpi=300)
	fig,_ = pyLOM.DMD.amplitudeFrequency(omega,bJov,norm=True)  # Amplitude vs frequency
	fig.savefig(os.path.join(OUTDIR,'amplitudeFrequency.png'),dpi=300)
	fig,_ = pyLOM.DMD.dampingFrequency(omega,delta)             # Damping ratio vs frequency
	fig.savefig(os.path.join(OUTDIR,'dampingFrequency.png'),dpi=300)


## Dump to ParaView
# Spatial modes (real and imaginary parts)
MODES = [1,2,3,4]
d.add_field('MODES_U_REAL',len(MODES),pyLOM.DMD.extract_modes(Phi,1,len(d),real=True,modes=MODES))
d.add_field('MODES_U_IMAG',len(MODES),pyLOM.DMD.extract_modes(Phi,1,len(d),real=False,modes=MODES))
pyLOM.io.pv_writer(m,d,'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_U_REAL','MODES_U_IMAG'],fmt='vtkh5')
# Extrapolation of the next NFORE instants
steps = np.arange(t.shape[0],t.shape[0]+NFORE,dtype=np.double)
d.add_field('VELXF',1,pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,steps))
pyLOM.io.pv_writer(m,d,'pred',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(NFORE,dtype=np.int32),times=t[0]+dt*steps,vars=['VELXF'],fmt='vtkh5')


## Print timings
pyLOM.cr_info()
