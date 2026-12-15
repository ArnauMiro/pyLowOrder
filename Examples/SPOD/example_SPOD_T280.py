#!/usr/bin/env python
#
# Example of SPOD of the flow past a square cylinder (Tensor Re 280).
#
# Last revision: 15/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM

pyLOM.gpu_device(gpu_per_node=4) # Detect GPU configuration


## Parameters
DATAFILE = os.path.join('DATA','Tensor_re280.h5') # set the path to Tensor_re280.h5
VARIABLE = 'VELOC'
NDFT     = 40 # snapshots of each block
NOLAP    = 15 # snapshots shared by consecutive blocks
OUTDIR   = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X = d[VARIABLE]
t = d.get_variable('time')


## Run SPOD
L,P,f,A = pyLOM.SPOD.run(X,t,nDFT=NDFT,nolap=NOLAP,remove_mean=True)
# Save the results
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.SPOD.save(os.path.join(OUTDIR,'SPOD_T280.h5'),L,P,f,d.partition_table,nvars=3,pointData=d.point)
# Six most energetic frequencies (positions in f, from 1)
MODES = [1,2,3,4,5,6]

## Dump to ParaView
# Spatial modes of the first block (real part)
d.add_field('MODES_U',len(MODES),pyLOM.SPOD.extract_modes(L,P,1,len(d),modes=MODES))
pyLOM.io.pv_writer(m,d.to_cpu(['MODES_U']),'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_U'],fmt='vtkh5')


## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	pyLOM.SPOD.plotSpectra(f,L)
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.SPOD.plotMode(L,P,f,m,d,1,pointData=d.point,modes=MODES[:2])


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
