#!/usr/bin/env python
#
# Example of PCA of the flow past a cylinder: explained variance, scores and
# Hotelling T2 score of the snapshots.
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
OUTDIR   = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X = d[VARIABLE]
t = d.get_variable('time')


## Run PCA
# The rows (features) are divided by their standard deviation (correlation PCA);
# use divide_variance='none' for the covariance PCA
comps,scores = pyLOM.PCA.run(X,divide_variance='std')
# Explained variance: squared norm of each column of the scores, relative to the total
P  = pyLOM.utils.gpu_to_cpu(scores)
ev = (P**2).sum(axis=0)/(P**2).sum()
pyLOM.pprint(0,'Explained variance of the first components:',np.round(ev[:4],4))
# Hotelling T2 score of the snapshots over the first two components
T2,T2_limit = pyLOM.PCA.T2score(scores,ncomp=2,confidence=0.99)
T2 = pyLOM.utils.gpu_to_cpu(T2)
pyLOM.pprint(0,'T2 limit (99%%) = %.2f, snapshots above it:'%T2_limit,np.nonzero(T2 > T2_limit)[0])


## Dump to ParaView
# Components of the u and v velocity (numbered from 1, as the POD modes)
COMPS = [1,2,3,4]
d.add_field('COMPS_U',len(COMPS),pyLOM.POD.extract_modes(comps,1,len(d),modes=COMPS))
d.add_field('COMPS_V',len(COMPS),pyLOM.POD.extract_modes(comps,2,len(d),modes=COMPS))
pyLOM.io.pv_writer(m,d.to_cpu(['COMPS_U','COMPS_V']),'components',basedir=os.path.join(OUTDIR,'components'),instants=[0],times=[0.],vars=['COMPS_U','COMPS_V'],fmt='vtkh5')


## Plots
# The scores are the same on every rank: plot them on one
if pyLOM.utils.is_rank_or_serial(root=0):
	fig,ax = plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
	for a,(i,j) in zip(ax,[(0,1),(0,2)]):
		sc = a.scatter(P[:,i],P[:,j],c=pyLOM.utils.gpu_to_cpu(t),s=12)
		a.set_xlabel(f'PC{i+1}'); a.set_ylabel(f'PC{j+1}'); a.set_aspect('equal','datalim')
	fig.colorbar(sc,ax=ax,label='t')
	fig,ax = plt.subplots(figsize=(8,4),layout='constrained')
	ax.plot(T2,'o',ms=4,label='T2')
	ax.axhline(T2_limit,color='k',ls='--',label='limit (99%)')
	ax.set_xlabel('Snapshot'); ax.set_ylabel('T2'); ax.legend()
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.POD.plotSnapshot(m,d,vars=['COMPS_U'],component=0,cmap='seismic',cpos='xy')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
