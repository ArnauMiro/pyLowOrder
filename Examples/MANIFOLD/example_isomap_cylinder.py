#!/usr/bin/env python
#
# Example of Isomap embedding of the snapshots of the flow past a cylinder.
#
# Last revision: 15/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import matplotlib.pyplot as plt
import pyLOM

pyLOM.gpu_device(gpu_per_node=4) # Detect GPU configuration


## Parameters
DATAFILE = os.path.join('DATA','CYLINDER.h5') # set the path to CYLINDER.h5
VARIABLE = 'VELOC'
DIMS     = 2  # dimensions of the embedding
NSIZE    = 12 # neighbours of each snapshot in the graph


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X = d[VARIABLE]
t = pyLOM.utils.gpu_to_cpu(d.get_variable('time'))


## Isomap: one point per snapshot, the same on every rank
Y,R,E = pyLOM.MANIFOLD.isomap(X,DIMS,NSIZE)
pyLOM.pprint(0,'Residual variance = %.4f'%R)


## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	fig,ax = plt.subplots(figsize=(6,5),layout='constrained')
	sc = ax.scatter(Y[0],Y[1],c=t,s=15)
	ax.set_aspect('equal','datalim'); ax.set_xlabel('Isomap 1'); ax.set_ylabel('Isomap 2')
	fig.colorbar(sc,ax=ax,label='t')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
