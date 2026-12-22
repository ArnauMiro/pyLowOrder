#!/usr/bin/env python
#
# Example of POD of the flow past a cylinder with a weighted inner product.
#
# Last revision: 14/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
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


## Inner product weight W: one value per row of X, distributed as the rows. A
## weight per cell from its position (1 + |x|^2, as in the testsuite) gives more
## importance to the far wake; on a non uniform mesh the cell volume is the usual
## choice. Each value is repeated for the components interleaved in the rows
xyzc = pyLOM.utils.cpu_to_gpu(m.xyzc) # on the GPU with the data, if available
W    = (1. + (xyzc**2).sum(axis=1)).repeat(X.shape[0]//xyzc.shape[0]).astype(X.dtype)


## Run POD
PSI,S,V = pyLOM.POD.run(X,remove_mean=True,W=W) # PSI are POD modes, W-orthonormal
# Truncate according to a residual
PSI,S,V = pyLOM.POD.truncate(PSI,S,V,r=5e-3)
# Save the results
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.POD.save(os.path.join(OUTDIR,'POD_cylinder_weighted.h5'),PSI,S,V,d.partition_table,nvars=2,pointData=d.point)
# Reconstruct the flow and add back the temporal mean removed by POD.run
X_POD  = pyLOM.POD.reconstruct(PSI,S,V)
X_POD += pyLOM.math.temporal_mean(X)[:,None]
pyLOM.pprint(0,'RMSE = %e, energy = %f'%(pyLOM.math.RMSE(X_POD,X),pyLOM.math.energy(X,X_POD)))
# The modes are orthonormal in the weighted inner product, U^T W U = I (summed over the ranks)
UtWU = pyLOM.math.matmulp(pyLOM.math.transpose(PSI),pyLOM.utils.ascontiguousarray(W[:,None]*PSI))
pyLOM.pprint(0,'max |U^T W U - I| = %.1e'%float(abs(UtWU - pyLOM.utils.cpu_to_gpu(np.eye(PSI.shape[1],dtype=PSI.dtype))).max()))


## Dump to ParaView
# Spatial modes
MODES = [1,2,3,4]
d.add_field('MODES_U',len(MODES),pyLOM.POD.extract_modes(PSI,1,len(d),modes=MODES))
d.add_field('MODES_V',len(MODES),pyLOM.POD.extract_modes(PSI,2,len(d),modes=MODES))
pyLOM.io.pv_writer(m,d.to_cpu(['MODES_U','MODES_V']),'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_U','MODES_V'],fmt='vtkh5')
# Reconstructed flow
d.add_field('VELOR',2,X_POD)
pyLOM.io.pv_writer(m,d.to_cpu([VARIABLE,'VELOR']),'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=[VARIABLE,'VELOR'],fmt='vtkh5')


## Plots
if pyLOM.utils.is_rank_or_serial(root=0):
	pyLOM.POD.plotResidual(S)
	pyLOM.POD.plotMode(V,t,modes=[1,3])
# pyvista only plots in serial
if pyLOM.utils.MPI_SIZE == 1:
	pyLOM.POD.plotSnapshot(m,d,vars=['MODES_U'],component=0,cmap='seismic',cpos='xy')
	pyLOM.POD.plotSnapshot(m,d,vars=['VELOR'],instant=0,component=0,cmap='jet',cpos='xy')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
