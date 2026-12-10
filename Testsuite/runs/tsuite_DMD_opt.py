#!/usr/bin/env python
#
# PYLOM Testsuite
# Optimized DMD (runOpt) and BOP-DMD (runBOP, forecastBOP) on synthetic data.
#
# case 'waves': two travelling waves with decay (continuous time eigenvalues
# -0.05 +- 1i and -0.2 +- 3.7i) on 3000 rows plus noise, 120 training and 40
# forecast snapshots. The rows are split over the ranks without overlap, so the
# serial and parallel runs print the same values.
# case 'latent': the wide 2 x 151 latent signal of tsuite_DMD_latent with
# noise, time delay embedding d = 2 and the full (unprojected) fit. Serial only.
# All the outputs are independent of the sign or phase of the modes.
#
# Last revision: 10/12/2026
from __future__ import print_function, division

import sys, os, json, numpy as np
import pyLOM


## Parameters
DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
PARAMS    = json.loads(str(sys.argv[4]).replace("'",'"').lower())
DTYPE     = np.dtype(PARAMS.get('dtype','float64'))     # precision of the data
CASE      = PARAMS.get('case','waves')                  # 'waves' or 'latent'
KIND      = PARAMS.get('kind','opt')                    # 'opt' for runOpt, 'bop' for runBOP
CONS      = tuple(PARAMS.get('eig_constraints',[]))     # eigenvalue constraints
NTRIALS   = PARAMS.get('ntrials',30)
SEED      = PARAMS.get('seed',1234)
os.makedirs(OUTDIR,exist_ok=True)

def gstats(a):
	'''Global minimum, maximum and mean of a distributed array'''
	a = np.asarray(a,dtype=np.float64)
	return (pyLOM.utils.mpi_reduce(float(a.min()),op='min',all=True),
			pyLOM.utils.mpi_reduce(float(a.max()),op='max',all=True),
			pyLOM.utils.mpi_reduce(float(a.sum()),op='sum',all=True)/pyLOM.utils.mpi_reduce(a.size,op='sum',all=True))

def grelerr(A,B):
	'''Relative error of A against B in the Frobenius norm, over all ranks'''
	num = pyLOM.utils.mpi_reduce(float(np.sum(np.abs(A-B)**2)),op='sum',all=True)
	den = pyLOM.utils.mpi_reduce(float(np.sum(np.abs(B)**2)),op='sum',all=True)
	return np.sqrt(num/den)


## Synthetic data
rng = np.random.default_rng(0)
if CASE == 'latent':
	St, dt, ntr, nfc, d, r = 0.17, 0.1, 100, 51, 2, 4
	t     = np.arange(ntr+nfc)*dt
	Zc    = np.vstack([np.cos(2*np.pi*St*t) + 0.15*np.cos(4*np.pi*St*t),
	                   np.sin(2*np.pi*St*t) + 0.15*np.sin(4*np.pi*St*t)])
	Z     = Zc + 0.05*rng.standard_normal(Zc.shape)
	X     = np.ascontiguousarray(pyLOM.DMD.hankel(Z[:,:ntr],d).astype(DTYPE))
	proj  = False
else:
	nx, dt, ntr, nfc, d, r = 3000, 0.05, 120, 40, 1, 4
	x     = np.linspace(0,15,nx)
	t     = np.arange(ntr+nfc)*dt
	Zc    = np.sin(np.outer(x,np.ones_like(t)) - t)*np.exp(-0.05*t) + 0.5*np.sin(0.4*np.outer(x,np.ones_like(t)) - 3.7*t)*np.exp(-0.2*t)
	Z     = Zc + 0.05*rng.standard_normal(Zc.shape)
	istart, iend = pyLOM.utils.worksplit(0,nx,pyLOM.utils.MPI_RANK)
	Zc    = Zc[istart:iend]
	X     = np.ascontiguousarray(Z[istart:iend,:ntr].astype(DTYPE))
	proj  = True
steps = np.arange(ntr+nfc,dtype=np.float64)


## Optimized DMD or BOP-DMD, without mean removal: the signals are sums of exponentials
if KIND == 'bop':
	muReal,muImag,Phi,bJov,stats = pyLOM.DMD.runBOP(X,r,dt=dt,remove_mean=False,proj=proj,ntrials=NTRIALS,trial_size=0.6,seed=SEED,eig_constraints=CONS)
else:
	muReal,muImag,Phi,bJov = pyLOM.DMD.runOpt(X,r,dt=dt,remove_mean=False,proj=proj,eig_constraints=CONS)
delta, omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)
X_DMD = pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,steps,d=d)
n     = X_DMD.shape[1]


## Testsuite output
pyLOM.pprint(0,'TSUITE error  =',grelerr(X_DMD[:,:ntr],Zc[:,:ntr]),grelerr(X_DMD[:,ntr:n],Zc[:,ntr:n]))
pyLOM.pprint(0,'TSUITE delta  =',delta.min(),delta.max(),delta.mean())
pyLOM.pprint(0,'TSUITE omega  =',np.abs(omega).min(),np.abs(omega).max(),np.abs(omega).mean())
pyLOM.pprint(0,'TSUITE mu     =',np.hypot(muReal,muImag).min(),np.hypot(muReal,muImag).max())
# Absolute values: min and max of a complex array may pick either member of a conjugate pair
pyLOM.pprint(0,'TSUITE Phi    =',*gstats(np.abs(Phi)))
pyLOM.pprint(0,'TSUITE bJov   =',np.abs(bJov).min(),np.abs(bJov).max(),np.abs(bJov).mean())
pyLOM.pprint(0,'TSUITE X_DMD  =',*gstats(X_DMD))
if KIND == 'bop':
	mean, var = pyLOM.DMD.forecastBOP(Phi,bJov,stats,steps[ntr:],d=d,seed=SEED)
	pyLOM.pprint(0,'TSUITE astd   =',stats['alphaReal_std'].mean(),stats['alphaImag_std'].mean(),stats['alpha_std'].mean())
	pyLOM.pprint(0,'TSUITE bstd   =',stats['b_std'].min(),stats['b_std'].max(),stats['b_std'].mean())
	pyLOM.pprint(0,'TSUITE Phistd =',*gstats(stats['Phi_std']))
	pyLOM.pprint(0,'TSUITE fmean  =',grelerr(mean,Zc[:,ntr:ntr+mean.shape[1]]),*gstats(mean))
	pyLOM.pprint(0,'TSUITE fstd   =',*gstats(np.sqrt(var)))
pyLOM.pprint(0,'TSUITE bits   =',*[np.finfo(a.dtype).bits for a in (muReal,Phi,bJov,delta,X_DMD)])


## Show and print timings
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
