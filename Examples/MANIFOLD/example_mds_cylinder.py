#!/usr/bin/env python
#
# Example of classical multidimensional scaling of the snapshots of the flow past a cylinder.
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
DIMS     = 2 # dimensions of the embedding


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X = d[VARIABLE]
t = pyLOM.utils.gpu_to_cpu(d.get_variable('time'))


## MDS: one point per snapshot, the same on every rank; on Euclidean
## distances these are the PCA scores without scaling, up to the sign
Y = pyLOM.MANIFOLD.mds(X,DIMS)
pyLOM.pprint(0,'Embedding dimensions kept:',Y.shape[0])


## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	fig,ax = plt.subplots(figsize=(6,5),layout='constrained')
	sc = ax.scatter(Y[0],Y[1],c=t,s=15)
	ax.set_aspect('equal','datalim'); ax.set_xlabel('MDS 1'); ax.set_ylabel('MDS 2')
	fig.colorbar(sc,ax=ax,label='t')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
