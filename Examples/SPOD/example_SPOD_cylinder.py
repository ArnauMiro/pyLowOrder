#!/usr/bin/env python
#
# Example of SPOD of the flow past a cylinder, with the reconstruction and the filtering of the flow.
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
# Blocks of two shedding periods: the shedding frequency and its first harmonic
# are not neighbour bins, so the leakage of the window does not mix them
NDFT     = 60 # snapshots of each block
NOLAP    = 45 # snapshots shared by consecutive blocks
OUTDIR   = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X = d[VARIABLE]
t = d.get_variable('time')


## Run SPOD
# The complex modes are kept (complex=True) to reconstruct the flow below
L,P,f,A = pyLOM.SPOD.run(X,t,nDFT=NDFT,nolap=NOLAP,remove_mean=True,complex=True)
# Save the results; A is needed to reconstruct
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.SPOD.save(os.path.join(OUTDIR,'SPOD_cylinder.h5'),L,P,f,d.partition_table,nvars=2,pointData=d.point,A=A)
# Shedding frequency (St = 1/6) and its first two harmonics (positions in f, from 1)
f_cpu = pyLOM.utils.gpu_to_cpu(f)
MODES = [int(np.argmin(np.abs(f_cpu - St)))+1 for St in [1/6,1/3,1/2]]


## Reconstruct the flow
# The temporal mean was removed in run, so the reconstruction is the fluctuating
# part of the flow, for the nt snapshots covered by the blocks
X_fluc = X - pyLOM.math.temporal_mean(X)[:,None]
X_SPOD = pyLOM.SPOD.reconstruct(P,A,f,nDFT=NDFT,nolap=NOLAP)
nt     = X_SPOD.shape[1]
X_fluc = X_fluc[:,:nt].copy()
pyLOM.pprint(0,'%d snapshots, RMSE = %e'%(nt,pyLOM.math.RMSE(X_SPOD,X_fluc)))
# Filtered flow: band from the shedding frequency to its first harmonic. Its
# quality is the fraction of the fluctuation energy it explains (squared cosine
# with the data); the rows are distributed, so the sums are reduced over the ranks
X_band = pyLOM.SPOD.reconstruct(P,A,f,nDFT=NDFT,nolap=NOLAP,fmin=0.15,fmax=0.35)
dot,nrm,nrmb = pyLOM.utils.mpi_reduce(np.array([float((X_fluc*X_band).sum()),float((X_fluc**2).sum()),float((X_band**2).sum())]),op='sum',all=True)
pyLOM.pprint(0,'Band 0.15 <= St <= 0.35 explains %.1f%% of the fluctuation energy'%(100*dot**2/(nrm*nrmb)))


## Dump to ParaView
# Spatial modes of the first block (real part and magnitude)
d.add_field('MODES_U_REAL',len(MODES),pyLOM.SPOD.extract_modes(L,P,1,len(d),modes=MODES,kind='real'))
d.add_field('MODES_U_ABS',len(MODES),pyLOM.SPOD.extract_modes(L,P,1,len(d),modes=MODES,kind='abs'))
pyLOM.io.pv_writer(m,d.to_cpu(['MODES_U_REAL','MODES_U_ABS']),'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_U_REAL','MODES_U_ABS'],fmt='vtkh5')
# Data, reconstructed and filtered flow for the nt reconstructed snapshots
d.add_field('VELOR',2,X_SPOD)
d.add_field('VELBAND',2,X_band)
pyLOM.io.pv_writer(m,d.to_cpu([VARIABLE,'VELOR','VELBAND']),'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(nt,dtype=np.int32),times=t[:nt],vars=[VARIABLE,'VELOR','VELBAND'],fmt='vtkh5')


## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	pyLOM.SPOD.plotSpectra(f,L)
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.SPOD.plotMode(L,P,f,m,d,1,pointData=d.point,modes=MODES[:2],cpos='xy')
	pyLOM.SPOD.plotSnapshot(m,d,vars=['VELBAND'],instant=0,component=0,cmap='seismic',cpos='xy')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
