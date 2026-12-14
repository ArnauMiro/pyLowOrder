#!/usr/bin/env python
#
# Example of SPOD.
#
# Last revision: 09/12/2026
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
pyLOM.SPOD.save('results.h5',L,P,f,d.partition_table,nvars=2,pointData=d.point,A=A) # A is needed to reconstruct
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
# The rows are distributed over the ranks, so the sums of the norms and
# inner products below are reduced over the whole domain.
Xf = pyLOM.utils.gpu_to_cpu(X - X.mean(axis=1)[:,None])
Xr = pyLOM.utils.gpu_to_cpu(pyLOM.SPOD.reconstruct(P,A,f,nDFT=npwin,nolap=nolap))
nt = Xr.shape[1]
Xf = Xf[:,:nt]
err, nrm = pyLOM.utils.mpi_reduce(np.array([np.sum((Xr-Xf)**2),np.sum(Xf**2)]),op='sum',all=True)
pyLOM.pprint(0,'full reconstruction of %d snapshots, relative error = %.3e'%(nt,np.sqrt(err/nrm)))
# Band-passed reconstruction keeping only the most energetic frequency:
# freqs are 1-based positions in the frequency vector f, sorted by
# decreasing energy as in SPOD.extract_modes, so it is the first one
Xb = pyLOM.utils.gpu_to_cpu(pyLOM.SPOD.reconstruct(P,A,f,nDFT=npwin,nolap=nolap,freqs=[1]))
# Fraction of the fluctuation energy explained by the band-passed field
# (squared cosine; note the norm of a single-frequency reconstruction is
# inflated by the 1/window deconvolution at the window edges)
dot, nrmb = pyLOM.utils.mpi_reduce(np.array([np.sum(Xf*Xb),np.sum(Xb**2)]),op='sum',all=True)
frac = dot**2/(nrm*nrmb)
pyLOM.pprint(0,'band-passed reconstruction at St = %g explaining %.1f%% of the fluctuation energy'%(float(pyLOM.utils.gpu_to_cpu(f)[0]),100.*frac))


## Dump to ParaView
# Reconstructed flow: full reconstruction and band-passed at the most
# energetic frequency. Only the nt snapshots covered by the window grid
# are recovered (nt <= number of snapshots), so the instants written are
# truncated to nt for all the fields.
d.add_field('VELOR',2,Xr)
d.add_field('VELBAND',2,Xb)
pyLOM.io.pv_writer(m,d.to_cpu(['VELOC','VELOR','VELBAND']),'flow',basedir='out/flow',instants=np.arange(nt,dtype=np.int32),times=t[:nt],vars=['VELOC','VELOR','VELBAND'],fmt='vtkh5')


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()