#!/usr/bin/env python
#
# Example of GPOD: rebuild a snapshot from a few known values.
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
SNAP     = 15   # snapshot to rebuild
MISSING  = 99.9 # percentage of missing values
OUTDIR   = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE]) # Send to GPU if available
X = d[VARIABLE]
t = d.get_variable('time')


## Training data without the snapshot, and the snapshot with missing values (zeros)
X_train = pyLOM.GPOD.delete_snapshot(X,SNAP,axis=1)
x_true  = pyLOM.utils.ascontiguousarray(X[:,SNAP])
x_gappy = pyLOM.GPOD.set_random_elements_to_zero(x_true,MISSING,seed=5)


## Gappy POD
gappy = pyLOM.GPOD.GappyPOD(
	centered=False,
	apply_truncation=True,
	truncation_param=-0.99,
	reconstruction_method='ridge',
	ridge_lambda=0.01,
)
gappy.fit(X_train)
x_rec = gappy.predict(x_gappy)


## Metrics
pyLOM.pprint(0,'MAE = %e, RMSE = %e, R2 = %f'%(pyLOM.math.MAE(x_true,x_rec),pyLOM.math.RMSE(x_true,x_rec,relative=False),pyLOM.math.r2(x_true,x_rec)))


## Dump to ParaView
d.add_field('VELXR',1,x_rec)
d.add_field('ERABS',1,abs(x_true - x_rec))
pyLOM.io.pv_writer(m,d.to_cpu([VARIABLE,'VELXR','ERABS']),'flow',basedir=os.path.join(OUTDIR,'flow'),instants=[SNAP],times=[t[SNAP]],vars=[VARIABLE,'VELXR','ERABS'],fmt='vtkh5')


## Plots
# The known values and pyvista use the local cells: only in serial
if pyLOM.utils.MPI_SIZE == 1:
	xyzc  = pyLOM.utils.gpu_to_cpu(m.xyzc)
	known = pyLOM.utils.gpu_to_cpu(x_gappy) != 0
	fig,ax = plt.subplots(figsize=(9,4),layout='constrained')
	sc = ax.scatter(xyzc[known,0],xyzc[known,1],c=pyLOM.utils.gpu_to_cpu(x_gappy)[known],cmap='jet',s=12)
	ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_title('Known values')
	fig.colorbar(sc,ax=ax,label='u')
	pyLOM.POD.plotSnapshot(m,d,vars=['VELXR'],instant=0,component=0,cmap='jet',cpos='xy')
	pyLOM.POD.plotSnapshot(m,d,vars=['ERABS'],instant=0,component=0,cmap='viridis',cpos='xy')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
