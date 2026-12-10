#!/usr/bin/env python
#
# PYLOM Testsuite
# Run SPOD on the cylinder dataset
#
# Last revision: 17/03/2023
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
m     = pyLOM.Mesh.load(DATAFILE)
d     = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X     = d.X(*VARIABLES,dtype=DTYPE)
t     = d.get_variable('time').astype(DTYPE)
npwin = PARAMS['npwin'] #Number of snapshots in each window
nolap = PARAMS['nolap'] #Number of overlapping snapshots between windows
CMPLX = PARAMS.get('complex',False)     # keep the complex modes
WGHTS = PARAMS.get('weights',False)     # inner product weight W
RECON = PARAMS.get('reconstruct',False) # reconstruction and IO round trip with A (needs complex)

def gstats(a):
	'''
	Minimum, maximum and mean of a distributed array over all the ranks
	'''
	mn  = pyLOM.utils.mpi_reduce(a.min() if a.size > 0 else np.inf,op='min',all=True)
	mx  = pyLOM.utils.mpi_reduce(a.max() if a.size > 0 else -np.inf,op='max',all=True)
	sm, n = pyLOM.utils.mpi_reduce(np.array([a.sum(),a.size],dtype=np.double),op='sum',all=True)
	return mn, mx, sm/n


## Run SPOD
W = None
if WGHTS:
	# A weight per point from its coordinates (cell centers for cell data),
	# repeated for the stacked variables, so that it does not depend on the partition
	xyz = m.xyz if d.point else m.xyzc
	W   = np.repeat(1. + np.sum(xyz**2,axis=1), X.shape[0]//max(xyz.shape[0],1)).astype(DTYPE)
L, P, f, A = pyLOM.SPOD.run(X,t,nDFT=npwin,nolap=nolap,remove_mean=True,W=W,complex=CMPLX)
if pyLOM.utils.is_rank_or_serial(root=0): 
    fig,_ = pyLOM.SPOD.plotSpectra(f, L)
    os.makedirs(OUTDIR,exist_ok=True)
    fig.savefig(os.path.join(OUTDIR, 'spectra.png'),dpi=300)
pyLOM.SPOD.save(os.path.join(OUTDIR, 'results.h5'),L,P,f,d.partition_table,nvars=len(VARIABLES),pointData=d.point,A=A if RECON else None)


## Testsuite output
# The complex modes are compared through their modulus, which does not
# depend on the arbitrary phase of each mode
Pp = np.abs(P) if CMPLX else P
M  = pyLOM.SPOD.extract_modes(L,P,1,len(d),modes=[1,2,3],kind='abs' if CMPLX else 'real')
pyLOM.pprint(0,'TSUITE X     =',X.min(),X.max(),X.mean())
pyLOM.pprint(0,'TSUITE L     =',L.min(),L.max(),L.mean())
pyLOM.pprint(0,'TSUITE p     =',Pp.min(),Pp.max(),Pp.mean())
pyLOM.pprint(0,'TSUITE f     =',f.min(),f.max(),f.mean())
pyLOM.pprint(0,'TSUITE modes =',M.min(),M.max(),M.mean())
pyLOM.pprint(0,'TSUITE bits  =',*[np.finfo(a.dtype).bits for a in (L,P,f,M)])
if RECON:
	# Block expansion coefficients (modulus, phase independent)
	pyLOM.pprint(0,'TSUITE A     =',*gstats(np.abs(A)))
	# Full reconstruction: the fluctuations of the snapshots covered by the blocks
	Xr = pyLOM.SPOD.reconstruct(P,A,f,nDFT=npwin,nolap=nolap)
	nt = Xr.shape[1]
	Xm = X[:,:nt] - X.mean(axis=1)[:,None]
	err, nrm = pyLOM.utils.mpi_reduce(np.array([np.sum((Xr-Xm)**2),np.sum(Xm**2)],dtype=np.double),op='sum',all=True)
	pyLOM.pprint(0,'TSUITE rec   =',nt,np.sqrt(err/nrm),*gstats(Xr))
	# Band-passed reconstruction with the most energetic frequency
	pyLOM.pprint(0,'TSUITE band  =',*gstats(pyLOM.SPOD.reconstruct(P,A,f,nDFT=npwin,nolap=nolap,freqs=[1])))
	# IO round trip: the two most energetic frequencies loaded from the file;
	# nDFT is inferred from f for an even window
	Ll, Pl, fl, Al = pyLOM.SPOD.load(os.path.join(OUTDIR, 'results.h5'),vars=['L','P','f','A'],nmod=2,ptable=d.partition_table)
	pyLOM.pprint(0,'TSUITE load  =',*gstats(pyLOM.SPOD.reconstruct(Pl,Al,fl,nDFT=0 if npwin % 2 == 0 else npwin,nolap=nolap)))


## Dump to ParaView
# Spatial modes
d.add_field('spatial_modes',3,pyLOM.SPOD.extract_modes(L,P,1,len(d),modes=[1,2,3]))
pyLOM.io.pv_writer(m,d,'modes',basedir=os.path.join(OUTDIR, 'modes'),instants=[0],times=[0.],vars=['spatial_modes'],fmt='vtkh5')


## Show and print timings
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')