#!/usr/bin/env python
#
# PYLOM Testsuite
# Run DMD on the cylinder dataset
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
RTRUNC    = PARAMS.get('r_trunc',1e-6) # truncation of the DMD


## Data loading
m  = pyLOM.Mesh.load(DATAFILE)
d  = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X  = d.X(*VARIABLES,dtype=DTYPE)
t  = d.get_variable('time').astype(DTYPE)
dt = t[1] - t[0]
# Inner product weight W: a weight per point from its coordinates (cell centers
# for cell data), repeated for the stacked variables, so that it does not depend on the partition
W = None
if PARAMS.get('weights',False):
	xyz = m.xyz if d.point else m.xyzc
	W   = np.repeat(1. + np.sum(xyz**2,axis=1), X.shape[0]//max(xyz.shape[0],1)).astype(DTYPE)


## Run DMD
Y = X[:,:100].copy() # Grab the first 100 and run DMD
muReal,muImag,Phi,bJov = pyLOM.DMD.run(Y,RTRUNC,remove_mean=False,W=W)
# A uniform weight c = 4 keeps the eigenvalues, scales the modes by 1/sqrt(c) = 1/2
# and the amplitudes by 2, so that the reconstruction does not change.
# Only in double precision: the check needs sqrt(4) = 2 exactly, and float32 builds compiled
# with -ffast-math compute sqrt and 1/x with approximate instructions (1 to 2 ulp)
WCHK = W is not None and DTYPE == np.float64
if WCHK:
	mr0,mi0,Phi0,b0 = pyLOM.DMD.run(Y,RTRUNC,remove_mean=False)
	mrc,mic,Phic,bc = pyLOM.DMD.run(Y,RTRUNC,remove_mean=False,W=np.full_like(W,4.))
	errMu  = max(np.abs(mrc-mr0).max(),np.abs(mic-mi0).max())
	errB   = np.abs(np.abs(bc)-2*np.abs(b0)).max()/np.abs(b0).max()
	errPhi = pyLOM.utils.mpi_reduce(np.abs(2*np.abs(Phic)-np.abs(Phi0)).max() if Phi0.size > 0 else 0.,op='max',all=True)
	errPhi = errPhi/pyLOM.utils.mpi_reduce(np.abs(Phi0).max() if Phi0.size > 0 else 0.,op='max',all=True)
# Compute frequency and damping ratio of the modes
delta, omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)
os.makedirs(OUTDIR,exist_ok=True)
pyLOM.DMD.save(os.path.join(OUTDIR, 'results.h5'),muReal,muImag,Phi,bJov,d.partition_table,nvars=len(VARIABLES),pointData=d.point)
# Reconstruction according to Jovanovic 2014
# Last 50 snapshots are predicted
# The eigenvalues are raised to the power of the time, so the time goes in steps
X_DMD = pyLOM.DMD.reconstruction_jovanovic(Phi,muReal,muImag,(t-t[0])/dt,bJov)
rmse  = pyLOM.math.RMSE(X_DMD.copy(),X.copy())


## Testsuite output
M_real = pyLOM.DMD.extract_modes(Phi,1,len(d),real=True,modes=[1,4,6,2,5,3])
M_imag = pyLOM.DMD.extract_modes(Phi,1,len(d),real=False,modes=[1,4,6,2,5,3])
pyLOM.pprint(0,'TSUITE RMSE   = %e'%rmse)
pyLOM.pprint(0,'TSUITE muReal =',muReal.min(),muReal.max(),muReal.mean())
pyLOM.pprint(0,'TSUITE muImag =',muImag.min(),muImag.max(),muImag.mean())
# Absolute values: min and max of a complex array may pick either member of a conjugate pair
pyLOM.pprint(0,'TSUITE Phi    =',np.abs(Phi).min(),np.abs(Phi).max(),np.abs(Phi).mean())
pyLOM.pprint(0,'TSUITE bJov   =',np.abs(bJov).min(),np.abs(bJov).max(),np.abs(bJov).mean())
pyLOM.pprint(0,'TSUITE delta  =',delta.min(),delta.max(),delta.mean())
pyLOM.pprint(0,'TSUITE omega  =',omega.min(),omega.max(),omega.mean())
pyLOM.pprint(0,'TSUITE Y      =',Y.min(),Y.max(),Y.mean())
pyLOM.pprint(0,'TSUITE X_DMD  =',X_DMD.min(),X_DMD.max(),X_DMD.mean())
pyLOM.pprint(0,'TSUITE M_real =',M_real.min(),M_real.max(),M_real.mean())
pyLOM.pprint(0,'TSUITE M_imag =',M_imag.min(),M_imag.max(),M_imag.mean())
pyLOM.pprint(0,'TSUITE bits   =',*[np.finfo(a.dtype).bits for a in (muReal,Phi,bJov,delta,X_DMD,M_real)])
if WCHK: pyLOM.pprint(0,'TSUITE wchk   =',errMu,errPhi,errB)


## DMD plots
if pyLOM.utils.is_rank_or_serial(0):
	fig,_ = pyLOM.DMD.ritzSpectrum(muReal,muImag)               # Ritz Spectrum
	fig.savefig(os.path.join(OUTDIR, 'ritzSpectrum.png'),dpi=300)
	fig,_ = pyLOM.DMD.amplitudeFrequency(omega,bJov,norm=False) # Amplitude vs frequency
	fig.savefig(os.path.join(OUTDIR, 'amplitudeFrequency.png'),dpi=300)
	fig,_ = pyLOM.DMD.dampingFrequency(omega,delta)             # Damping ratio vs frequency
	fig.savefig(os.path.join(OUTDIR, 'dampingFrequency.png'),dpi=300)


## Dump to ParaView
# Spatial modes
d.add_field('MODES_REAL',6,pyLOM.DMD.extract_modes(Phi,1,len(d),real=True,modes=[1,4,6,2,5,3]))
d.add_field('MODES_IMAG',6,pyLOM.DMD.extract_modes(Phi,1,len(d),real=False,modes=[1,4,6,2,5,3]))
pyLOM.io.pv_writer(m,d,'modes',basedir=os.path.join(OUTDIR, 'modes'),instants=[0],times=[0.],vars=['MODES_REAL','MODES_IMAG'],fmt='vtkh5')

# Temporal evolution
d.add_field('RECON',len(VARIABLES),X_DMD)
pyLOM.io.pv_writer(m,d,'flow',basedir=os.path.join(OUTDIR, 'flow'),instants=np.arange(t.shape[0],dtype=np.int32),times=t,vars=VARIABLES+['RECON'],fmt='vtkh5')


## Show and print timings
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')