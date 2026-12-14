#!/usr/bin/env python
#
# PYLOM Testsuite POD
#
# Last revision: 14/12/2026
from __future__ import print_function, division

import sys, os, json, numpy as np
import pyLOM


## Parameters
DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
PARAMS    = json.loads(str(sys.argv[4]).replace("'",'"').lower())
DTYPE     = np.dtype(PARAMS.get('dtype','float64')) # precision of the data and of every input

## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X = d.X(*VARIABLES,dtype=DTYPE)
t = d.get_variable('time').astype(DTYPE)
# Inner product weight W: a weight per point from its coordinates (cell centers
# for cell data), repeated for the stacked variables, so that it does not depend on the partition
W = None
if PARAMS.get('weights',False):
	xyz = m.xyz if d.point else m.xyzc
	W   = np.repeat(1. + np.sum(xyz**2,axis=1), X.shape[0]//max(xyz.shape[0],1)).astype(DTYPE)


## Run POD
PSI,S,V = pyLOM.POD.run(X,W=W,**PARAMS['run']) # PSI are POD modes
if W is not None:
	# The modes are W-orthonormal: U^T W U = I (first 10 modes)
	K    = min(PSI.shape[1],10)
	Uk   = np.ascontiguousarray(PSI[:,:K])
	orth = np.abs(pyLOM.math.matmulp(pyLOM.math.transpose(Uk),np.ascontiguousarray(W[:,None]*Uk))-np.eye(K,dtype=DTYPE)).max()
	wchk = [orth]
	# A uniform weight c = 4 scales the singular values by sqrt(c) = 2 and the modes by 1/2.
	# Only in double precision: the check needs sqrt(4) = 2 exactly, and float32 builds compiled
	# with -ffast-math compute sqrt and 1/x with approximate instructions (1 to 2 ulp)
	if DTYPE == np.float64:
		U0,S0,_ = pyLOM.POD.run(X,**PARAMS['run'])
		Uc,Sc,_ = pyLOM.POD.run(X,W=np.full_like(W,4.),**PARAMS['run'])
		errS = np.abs(Sc[:K]-2*S0[:K]).max()/S0[0]
		errU = pyLOM.utils.mpi_reduce(np.abs(2*np.abs(Uc[:,:K])-np.abs(U0[:,:K])).max() if U0.size > 0 else 0.,op='max',all=True)
		errU = errU/pyLOM.utils.mpi_reduce(np.abs(U0[:,:K]).max() if U0.size > 0 else 0.,op='max',all=True)
		wchk += [errS,errU]
if pyLOM.utils.is_rank_or_serial(root=0): 
	fig,_ = pyLOM.POD.plotResidual(S)
	os.makedirs(OUTDIR,exist_ok=True)
	fig.savefig(os.path.join(OUTDIR, 'residuals.png'),dpi=300)
# Truncate according to a residual
PSI,S,V = pyLOM.POD.truncate(PSI,S,V,r=PARAMS['r_trunc'])
pyLOM.POD.save(os.path.join(OUTDIR, 'results.h5'),PSI,S,V,d.partition_table,nvars=len(VARIABLES),pointData=d.point)
# Reconstruct the flow
X_POD = pyLOM.POD.reconstruct(PSI,S,V)
# POD.run removes the temporal mean by default: add it back to compare with the data
if PARAMS['run'].get('remove_mean',True): X_POD += pyLOM.math.temporal_mean(X)[:,None]
# Compute RMSE
rmse = pyLOM.math.RMSE(X_POD,X)


## Testsuite output
M = pyLOM.POD.extract_modes(PSI,1,len(d),modes=PARAMS['modes'])
pyLOM.pprint(0,'TSUITE RMSE  = %e'%rmse)
pyLOM.pprint(0,'TSUITE X     =',X.min(),X.max(),X.mean())
pyLOM.pprint(0,'TSUITE S     =',S.min(),S.max(),S.mean())
pyLOM.pprint(0,'TSUITE V     =',V.min(),V.max(),V.mean())
pyLOM.pprint(0,'TSUITE X_POD =',X_POD.min(),X_POD.max(),X_POD.mean())
pyLOM.pprint(0,'TSUITE modes =',M.min(),M.max(),M.mean())
pyLOM.pprint(0,'TSUITE bits  =',*[np.finfo(a.dtype).bits for a in (PSI,S,V,X_POD,M)])
if W is not None: pyLOM.pprint(0,'TSUITE wchk  =',*wchk)


## Dump to ParaView
# Spatial modes
d.add_field('spatial_modes',len(PARAMS['modes']),pyLOM.POD.extract_modes(PSI,1,len(d),modes=PARAMS['modes']))
pyLOM.io.pv_writer(m,d,'modes',basedir=os.path.join(OUTDIR, 'modes'),instants=[0],times=[0.],vars=['spatial_modes'],fmt='vtkh5')

# Temporal evolution
d.add_field('RECON',len(VARIABLES),X_POD)
pyLOM.io.pv_writer(m,d,'flow',basedir=os.path.join(OUTDIR, 'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=VARIABLES+['RECON'],fmt='vtkh5')


## Plot POD mode
if pyLOM.utils.is_rank_or_serial(0):
	# 0 - module, 1,2 - components
	fig, _ = pyLOM.POD.plotMode(V[:,:-1],t[:-1],modes=PARAMS['modes'])
	for i,f in enumerate(fig): f.savefig(os.path.join(OUTDIR,'modes_%d.png'%i),dpi=300)


## Show and print timings
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')