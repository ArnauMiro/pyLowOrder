#!/usr/bin/env python
#
# Example of SPOD of the pressure of a jet.
#
# Last revision: 15/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM

pyLOM.gpu_device(gpu_per_node=4) # Detect GPU configuration


## Parameters
DATAFILE = os.path.join('DATA','jetLES.h5') # set the path to jetLES.h5
VARIABLE = 'PRESS'
NDFT     = 150 # snapshots of each block
NOLAP    = 50 # snapshots shared by consecutive blocks
OUTDIR   = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
# Every tenth snapshot (the columns must be contiguous for the compiled routines)
X = d[VARIABLE][:,::10].copy()
t = d.get_variable('time')[::10].copy()


## Run SPOD
L,P,f,A = pyLOM.SPOD.run(X,t,nDFT=NDFT,nolap=NOLAP,remove_mean=True)
# Save the results
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.SPOD.save(os.path.join(OUTDIR,'SPOD_jet.h5'),L,P,f,d.partition_table,nvars=1,pointData=d.point)
# Six most energetic frequencies (positions in f, from 1)
MODES = [1,2,3,4,5,6]

## Dump to ParaView
# Spatial modes of the first block (real part)
d.add_field('MODES_P',len(MODES),pyLOM.SPOD.extract_modes(L,P,1,len(d),modes=MODES))
pyLOM.io.pv_writer(m,d.to_cpu(['MODES_P']),'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_P'],fmt='vtkh5')


## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	pyLOM.SPOD.plotSpectra(f,L)
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.SPOD.plotMode(L,P,f,m,d,1,pointData=d.point,modes=MODES[:2],cpos='xy')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
