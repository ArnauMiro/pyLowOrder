#!/usr/bin/env python
#
# Example of SPOD.
#
# Last revision: 17/03/2023
from __future__ import print_function, division

import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np

import pyLOM

pyLOM.gpu_device(gpu_per_node=4)


## Parameters
DATAFILE = './DATA/CYLINDER.h5'
VARIABLE = 'VELOC'


## Data loading
m     = pyLOM.Mesh.load(DATAFILE)
d     = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table).to_gpu([VARIABLE])
X     = d[VARIABLE]
t     = d.get_variable('time')
npwin = 40 #Number of snapshots in each window
nolap = 15 #Number of overlapping snapshots between windows


## Run SPOD
# The complex form of the modes is retained (complex=True) so that the
# decomposition can be inverted below to reconstruct the flow
L, P, f, A = pyLOM.SPOD.run(X,t,nDFT=npwin,nolap=nolap,remove_mean=True,complex=True)
pyLOM.SPOD.save('results.h5',L,P,f,d.partition_table,nvars=2,pointData=d.point)
if pyLOM.utils.is_rank_or_serial(root=0): pyLOM.SPOD.plotSpectra(f, L)


## Dump to ParaView
# Spatial modes
d.add_field('spatial_modes_U',6,pyLOM.SPOD.extract_modes(L,P,1,len(d),modes=[1,2,3,4,5,6]))
pyLOM.io.pv_writer(m,d.to_cpu(['spatial_modes_U']),'modes',basedir='out/modes',instants=[0],times=[0.],vars=['spatial_modes_U'],fmt='vtkh5')
pyLOM.SPOD.plotMode(L,P,f,m,d,1,pointData=d.point,modes=[1,2,3,4,5,6],cpos='xy')


## Reconstruct the flow from the SPOD decomposition
# The complex modes retain the phase of the windowed Fourier realizations,
# so P and A can be inverted (SPOD.reconstruct) to recover the flow. Since
# the temporal mean was removed inside run, the result is the fluctuating
# part of the flow. Only the snapshots covered by the window grid are
# recovered: nt = nDFT*nBlks-(nBlks-1)*nolap <= number of snapshots.
Xf = pyLOM.utils.gpu_to_cpu(X - X.mean(axis=1)[:,None])
Xr = pyLOM.utils.gpu_to_cpu(pyLOM.SPOD.reconstruct(P,A,f,nDFT=npwin,nolap=nolap))
nt = Xr.shape[1]
pyLOM.pprint(0,'full reconstruction of %d snapshots, relative error = %.3e'%(nt,np.linalg.norm(Xr-Xf[:,:nt])/np.linalg.norm(Xf[:,:nt])))
# Band-passed reconstruction keeping only the most energetic frequency:
# freqs are 1-based positions in the energy-sorted frequency vector f,
# as in SPOD.extract_modes
jf = int(np.argmax(pyLOM.utils.gpu_to_cpu(L)[:,0])) + 1
Xb = pyLOM.utils.gpu_to_cpu(pyLOM.SPOD.reconstruct(P,A,f,nDFT=npwin,nolap=nolap,freqs=[jf]))
# Fraction of the fluctuation energy explained by the band-passed field
# (squared cosine; note the norm of a single-frequency reconstruction is
# inflated by the 1/window deconvolution at the window edges)
frac = np.abs(np.vdot(Xf[:,:nt].ravel(),Xb.ravel()))**2/(np.linalg.norm(Xf[:,:nt])**2*np.linalg.norm(Xb)**2)
pyLOM.pprint(0,'band-passed reconstruction at f = %g Hz explaining %.1f%% of the fluctuation energy'%(float(pyLOM.utils.gpu_to_cpu(f)[jf-1]),100.*frac))


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()