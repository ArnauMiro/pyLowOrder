#!/usr/bin/env python
#
# Example of POD of several datasets (POD.runMulti).
#
# The snapshots of the jet are split in time into three datasets of
# different lengths, which share the mesh. The modes are common to
# all the datasets and each dataset gets its own temporal coefficients.
#
# Last revision: 14/12/2026
from __future__ import print_function, division

import mpi4py
mpi4py.rc.recv_mprobe = False

import os
import numpy as np
import pyLOM


## Parameters
DATAFILE = os.path.join('DATA','jetLES.h5') # set the path to jetLES.h5
VARIABLE = 'PRESS'
NMODES   = 10
OUTDIR   = 'out'


## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X = d[VARIABLE][:,::10].copy()
t = d.get_variable('time')[::10].copy()
# Split the snapshots into three datasets of different lengths
# (the columns must be contiguous for the compiled routines)
nt     = X.shape[1]
bounds = [0, int(0.3*nt), int(0.65*nt), nt]
Xs     = [np.ascontiguousarray(X[:,i0:i1]) for i0,i1 in zip(bounds[:-1],bounds[1:])]


## Run POD of the three datasets together
# 'gram' is exact; 'randomized' (the default) only computes the first NMODES modes.
# Each dataset removes its own mean (mean='dataset'); mean='global' removes one mean.
U, S, V   = pyLOM.POD.runMulti(Xs,NMODES,method='gram')
Ur,Sr,Vr  = pyLOM.POD.runMulti(Xs,NMODES,method='randomized',seed=25)
pyLOM.pprint(0,'Singular values, exact     :',S[:NMODES])
pyLOM.pprint(0,'Singular values, randomized:',Sr)
if pyLOM.utils.is_rank_or_serial(root=0): pyLOM.POD.plotResidual(S)
# Truncate to 90% of the cumulative energy: the number of modes only depends on S,
# so every dataset keeps the same modes
U, S, _ = pyLOM.POD.truncate(U,S,V[0],r=-0.9)
V       = [Vi[:S.shape[0]] for Vi in V]
pyLOM.pprint(0,'Modes kept:',S.shape[0])
# The temporal coefficients are stored together, one dataset after another
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.POD.save(os.path.join(OUTDIR,'POD_multi.h5'),U,S,np.hstack(V),d.partition_table,nvars=1,pointData=d.point)


## Reconstruct each dataset (without its mean) from the common modes
for ii, (Xi, Vi) in enumerate(zip(Xs,V)):
	Yi    = pyLOM.math.subtract_mean(Xi,pyLOM.math.temporal_mean(Xi))
	X_POD = pyLOM.POD.reconstruct(U,S,Vi)
	pyLOM.pprint(0,'Dataset %d: RMSE = %e, energy = %f' % (ii,pyLOM.math.RMSE(X_POD,Yi),pyLOM.math.energy(Yi,X_POD)))


## Dump to ParaView
# Spatial modes
d.add_field('MODES_P',6,pyLOM.POD.extract_modes(U,1,len(d),modes=[1,2,3,4,5,6]))
pyLOM.io.pv_writer(m,d,'modes',basedir=os.path.join(OUTDIR,'modes'),instants=[0],times=[0.],vars=['MODES_P'],fmt='vtkh5')


## Plot the temporal coefficients of each dataset
if pyLOM.utils.is_rank_or_serial(0):
	for Vi, i0, i1 in zip(V,bounds[:-1],bounds[1:]):
		pyLOM.POD.plotMode(Vi,t[i0:i1],modes=[1,2,3])


## Show and print timings
pyLOM.cr_info()
pyLOM.show_plots()
