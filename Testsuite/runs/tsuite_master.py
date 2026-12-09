#!/usr/bin/env python
#
# PYLOM Testsuite: empty partition
#
# Rank 0 is a master without data, as in Alya: its partition is empty ((0,ndim)
# points and (0,nt) fields) and the data is split over the other ranks. POD
# (TSQR and randomized), DMD and SPOD run on it and the POD results are saved and
# loaded back. Every printed value is global (the same on every rank), so the
# output does not depend on the number of ranks.
#
# Last revision: 07/12/2026
from __future__ import print_function, division

import sys, os, json, numpy as np
import pyLOM
from pyLOM.utils import MPI_SIZE, mpi_reduce


## Parameters
DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
PARAMS    = json.loads(str(sys.argv[4]).replace("'",'"').lower())
DTYPE     = np.dtype(PARAMS.get('dtype','float64')) # precision of the data and of every input


## Data loading: rank 0 is the master, the data goes to ranks 1 to MPI_SIZE-1
pt0    = pyLOM.io.h5_load_partition_table(DATAFILE)
ptable = pyLOM.PartitionTable.new(max(MPI_SIZE-1,1),int(np.sum(pt0.Elements)),int(np.sum(pt0.Points)),has_master=True)
d      = pyLOM.Dataset.load(DATAFILE,ptable=ptable)
X      = d.X(*VARIABLES,dtype=DTYPE)
t      = d.get_variable('time').astype(DTYPE)
dt     = t[1] - t[0]
os.makedirs(OUTDIR,exist_ok=True)


## POD with TSQR (mean removed, so the data matrix is rank deficient)
U,S,V  = pyLOM.POD.run(X,remove_mean=True)
I      = pyLOM.math.matmulp(pyLOM.math.transpose(U),U)
orth   = np.abs(I - np.eye(I.shape[0],dtype=I.dtype)).max() # also the last mode, the null direction of the mean
U,S,V  = pyLOM.POD.truncate(U,S,V,r=PARAMS['r_trunc'])
X_POD  = pyLOM.POD.reconstruct(U,S,V)
rmse   = pyLOM.math.RMSE(X_POD,pyLOM.math.subtract_mean(X,pyLOM.math.temporal_mean(X)))
# Save and load back with the master
pyLOM.POD.save(os.path.join(OUTDIR, 'results.h5'),U,S,V,d.partition_table,nvars=len(VARIABLES),pointData=d.point)
U2,S2,V2 = pyLOM.POD.load(os.path.join(OUTDIR, 'results.h5'),ptable=d.partition_table)
reload = max(mpi_reduce(np.abs(U2-U).max() if U.size > 0 else 0.,op='max',all=True),np.abs(S2-S).max(),np.abs(V2-V).max())


## Randomized POD
Ur,Sr,Vr = pyLOM.POD.run(X,remove_mean=False,method='randomized',r=8,q=3,seed=25)
rmser    = pyLOM.math.RMSE(pyLOM.POD.reconstruct(Ur,Sr,Vr),X)


## DMD
muReal,muImag,Phi,bJov = pyLOM.DMD.run(X,PARAMS['r_dmd'],remove_mean=False)
delta, omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)
X_DMD  = pyLOM.DMD.reconstruction_jovanovic(Phi,muReal,muImag,(t-t[0])/dt,bJov)
rmsed  = pyLOM.math.RMSE(X_DMD.copy(),X)


## SPOD
L,P,f,A = pyLOM.SPOD.run(X,t,nDFT=PARAMS['npwin'],nolap=PARAMS['nolap'],remove_mean=True)


## Testsuite output
pyLOM.pprint(0,'TSUITE points    =',mpi_reduce(X.shape[0],op='sum',all=True),mpi_reduce(int(X.shape[0] == 0),op='sum',all=True))
pyLOM.pprint(0,'TSUITE POD_S     =',S.min(),S.max(),S.mean())
pyLOM.pprint(0,'TSUITE POD_V     =',np.abs(V).min(),np.abs(V).max(),np.abs(V).mean())
pyLOM.pprint(0,'TSUITE POD_orth  =',orth)
pyLOM.pprint(0,'TSUITE POD_RMSE  =',rmse)
pyLOM.pprint(0,'TSUITE POD_load  =',reload)
pyLOM.pprint(0,'TSUITE rPOD_S    =',Sr.min(),Sr.max(),Sr.mean())
pyLOM.pprint(0,'TSUITE rPOD_RMSE =',rmser)
pyLOM.pprint(0,'TSUITE DMD_mu    =',muReal.mean(),np.abs(muImag).mean(),muReal.shape[0])
pyLOM.pprint(0,'TSUITE DMD_delta =',delta.min(),delta.mean())
pyLOM.pprint(0,'TSUITE DMD_amp   =',np.abs(bJov).max(),np.abs(bJov).mean())
pyLOM.pprint(0,'TSUITE DMD_RMSE  =',rmsed)
pyLOM.pprint(0,'TSUITE SPOD_L    =',L.min(),L.max(),L.mean())
pyLOM.pprint(0,'TSUITE SPOD_f    =',f.min(),f.max(),f.shape[0])
pyLOM.pprint(0,'TSUITE bits      =',*[np.finfo(a.dtype).bits for a in (U,S,V,Sr,muReal,L)])


## Show and print timings
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
