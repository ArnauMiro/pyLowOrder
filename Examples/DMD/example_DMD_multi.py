#!/usr/bin/env python
#
# Example of DMD of several datasets (DMD.runMulti).
#
# The snapshots of the jet are split in time into three datasets of
# different lengths, which share the mesh and the time step. The datasets
# share the eigenvalues and the modes, and each one gets its own amplitudes.
#
# Last revision: 01/12/2026
from __future__ import print_function, division

import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Parameters
DATAFILE = './DATA/jetLES.h5'
VARIABLE = 'PRESS'


## Data loading
m  = pyLOM.Mesh.load(DATAFILE)
d  = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X  = d[VARIABLE][:,::10].copy()
t  = d.get_variable('time')[::10].copy()
dt = t[1] - t[0]
# Split the snapshots into three datasets of different lengths
# (the columns must be contiguous for the compiled routines)
nt     = X.shape[1]
bounds = [0, int(0.3*nt), int(0.65*nt), nt]
Xs     = [np.ascontiguousarray(X[:,i0:i1]) for i0,i1 in zip(bounds[:-1],bounds[1:])]


## Run DMD of the three datasets together
# The snapshot pairs are taken inside each dataset, never across two of them.
# With an exact method ('padding' or 'gram') r truncates as in DMD.run (here a residual);
# with a randomized method it is the number of modes.
muReal,muImag,Phi,bJov = pyLOM.DMD.runMulti(Xs,1e-6,remove_mean=False,method='padding')
pyLOM.pprint(0,'Modes:',muReal.shape[0])
# Compute frequency and damping ratio of the modes
delta, omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)
# Amplitude of each mode over all the datasets, the one used to order the modes
amp = np.sqrt(sum(np.abs(bi)**2 for bi in bJov))


## Reconstruct each dataset from its own amplitudes
# The eigenvalues are raised to the power of the time, so the time goes in steps
for ii, (Xi, bi) in enumerate(zip(Xs,bJov)):
	X_DMD = pyLOM.DMD.reconstruction_jovanovic(Phi,muReal,muImag,np.arange(Xi.shape[1],dtype=np.double),bi)
	pyLOM.pprint(0,'Dataset %d: RMSE = %e' % (ii,pyLOM.math.RMSE(np.ascontiguousarray(X_DMD),Xi)))


## DMD plots
if pyLOM.utils.is_rank_or_serial(0):
	pyLOM.DMD.ritzSpectrum(muReal,muImag)               # Ritz Spectrum
	pyLOM.DMD.dampingFrequency(omega,delta)             # Damping ratio vs frequency
	for bi in bJov:                                     # Amplitude vs frequency of each dataset
		pyLOM.DMD.amplitudeFrequency(omega,bi,norm=False)


## Dump to ParaView
# Spatial modes
d.add_field('P_MODES_REAL',6,pyLOM.DMD.extract_modes(Phi,1,len(d),real=True,modes=[1,2,3,4,5,6]))
d.add_field('P_MODES_IMAG',6,pyLOM.DMD.extract_modes(Phi,1,len(d),real=False,modes=[1,2,3,4,5,6]))
pyLOM.io.pv_writer(m,d,'modes',basedir='out/modes',instants=[0],times=[0.],vars=['P_MODES_REAL','P_MODES_IMAG'],fmt='vtkh5')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
