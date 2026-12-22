#!/usr/bin/env python
#
# Example of GPOD: fill the gaps of a snapshot matrix with missing values.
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
VARIABLE = 'VELOX'
MISSING  = 0.15 # fraction of missing values
NITER    = 10   # iterations of the reconstruction
OUTDIR   = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X = d[VARIABLE]
t = d.get_variable('time')


## Incomplete snapshot matrix: the missing values are marked with zeros
rng     = np.random.default_rng(5)
missing = pyLOM.utils.cpu_to_gpu(rng.random(X.shape) < MISSING)
X_gappy = X*(~missing)


## Fill the gaps
# A number of modes keeps every iteration cheap: on a matrix filled with means a
# fraction of the cumulative sum of the singular values keeps almost all the modes
gappy = pyLOM.GPOD.GappyPOD(
	centered=False,
	apply_truncation=True,
	truncation_param=12,
	reconstruction_method='ridge',
	ridge_lambda=0.1,
)
X_rec,eig_spec,cum_S = gappy.reconstruct_full_set(X_gappy,NITER)


## Metrics
pyLOM.pprint(0,'MAE = %e, RMSE = %e, R2 = %f'%(pyLOM.math.MAE(X,X_rec),pyLOM.math.RMSE(X,X_rec,relative=False),pyLOM.math.r2(X,X_rec)))


## Dump to ParaView
d.add_field('VELXF',1,X_rec)
pyLOM.io.pv_writer(m,d.to_cpu([VARIABLE,'VELXF']),'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=[VARIABLE,'VELXF'],fmt='vtkh5')


## Plots
# Eigenvalue spectrum of the complete data and of the filled matrix at some iterations
_,S,_ = pyLOM.POD.run(X,remove_mean=True)
if pyLOM.utils.is_rank_or_serial(root=0):
	S2       = pyLOM.utils.gpu_to_cpu(S**2/(S**2).sum())
	eig_spec = pyLOM.utils.gpu_to_cpu(eig_spec)
	modes    = np.arange(1,S2.shape[0])
	fig,ax = plt.subplots(figsize=(8,5),layout='constrained')
	ax.semilogy(modes,S2[:-1],'ko',ms=4,label='Complete data')
	for it in [0,NITER//2,NITER-1]:
		ax.semilogy(modes,eig_spec[:-1,it],label=f'Iteration {it+1}')
	ax.set_xlabel('Mode'); ax.set_ylabel('Eigenvalue spectrum'); ax.set_title('Ridge gappy POD'); ax.legend()
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.POD.plotSnapshot(m,d,vars=['VELXF'],instant=0,component=0,cmap='jet',cpos='xy')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
