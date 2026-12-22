#!/usr/bin/env python
#
# Example of POD of the velocity of a channel flow.
#
# Last revision: 14/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Parameters
DATAFILE  = os.path.join('DATA','CHANNEL.h5') # set the path to CHANNEL.h5
VARIABLES = ['VELOX','VELOY','VELOZ']
OUTDIR    = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
# The three components are interleaved point by point, as a vector field
X = d.X(*VARIABLES)
t = d.get_variable('time')


## Run POD
PSI,S,V = pyLOM.POD.run(X,remove_mean=True) # PSI are POD modes
# Truncate to a number of modes
PSI,S,V = pyLOM.POD.truncate(PSI,S,V,r=5)
# Save the results
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.POD.save(os.path.join(OUTDIR,'POD_channel.h5'),PSI,S,V,d.partition_table,nvars=3,pointData=d.point)
# Reconstruct the flow and add back the temporal mean removed by POD.run
X_POD  = pyLOM.POD.reconstruct(PSI,S,V)
X_POD += pyLOM.math.temporal_mean(X)[:,None]
pyLOM.pprint(0,'RMSE = %e, energy = %f'%(pyLOM.math.RMSE(X_POD,X),pyLOM.math.energy(X,X_POD)))


## Dump to ParaView
# Spatial modes
MODES = [1,2,3,4]
d.add_field('MODES_U',len(MODES),pyLOM.POD.extract_modes(PSI,1,len(d),modes=MODES))
d.add_field('MODES_V',len(MODES),pyLOM.POD.extract_modes(PSI,2,len(d),modes=MODES))
d.add_field('MODES_W',len(MODES),pyLOM.POD.extract_modes(PSI,3,len(d),modes=MODES))
pyLOM.io.pv_writer(m,d,'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_U','MODES_V','MODES_W'],fmt='vtkh5')
# Original and reconstructed flow
d.add_field('VELOC',3,X)
d.add_field('VELOR',3,X_POD)
pyLOM.io.pv_writer(m,d,'flow',basedir=os.path.join(OUTDIR,'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=['VELOC','VELOR'],fmt='vtkh5')


## Plots, saved to files
if pyLOM.utils.is_rank_or_serial(root=0):
	fig,_ = pyLOM.POD.plotResidual(S)
	fig.savefig(os.path.join(OUTDIR,'residuals.png'),dpi=300)
	figs,_ = pyLOM.POD.plotMode(V,t,modes=[1,2,3,4])
	for fig,mode in zip(figs,[1,2,3,4]): fig.savefig(os.path.join(OUTDIR,'modes','mode_%d.png'%mode))


## Print timings
pyLOM.cr_info()
