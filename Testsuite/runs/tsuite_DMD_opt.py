#!/usr/bin/env python
#
# PYLOM Testsuite
# Optimized DMD (runOpt) and BOP-DMD (runBOP, forecastBOP) on synthetic data.
#
# case 'waves': two travelling waves with decay (continuous time eigenvalues
# -0.05 +- 1i and -0.2 +- 3.7i, or +0.05 +- 1i with grow) on 3000 rows plus
# noise, 120 training and 40 forecast snapshots. The rows are split over the
# ranks without overlap, so the serial and parallel runs print the same values.
# With uneven, the training snapshots are taken at random instants.
# case 'latent': the wide 2 x 151 latent signal of tsuite_DMD_latent with
# noise, time delay embedding d = 2 and the full (unprojected) fit. Serial only.
# With init 'dmd' the fit starts from the exact DMD eigenvalues: it must reach the
# result of the default start, and find the eigenvalues of coarse data without noise
# in one iteration, which the default start does not.
# Every run saves the results (and the BOP-DMD statistics) and loads them back.
# All the outputs are independent of the sign or phase of the modes.
#
# Last revision: 29/12/2026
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
RANK      = PARAMS.get('r',4)                           # rank of the fit
CONS      = tuple(PARAMS.get('eig_constraints',[]))     # eigenvalue constraints
LIMIT     = PARAMS.get('real_eig_limit',None)           # limit of the real parts for 'limited'
GROW      = PARAMS.get('grow',False)                    # the first wave grows instead of decaying
UNEVEN    = PARAMS.get('uneven',False)                  # training snapshots at random instants
RMEAN     = PARAMS.get('remove_mean',False)             # remove the temporal mean
NTRIALS   = PARAMS.get('ntrials',30)
BADBAGS   = PARAMS.get('remove_bad_bags',False)         # keep only the trials that converge
TOL       = PARAMS.get('tol',1e-6)                      # tolerance of the variable projection
DRAW      = PARAMS.get('draw','paper')                  # how forecastBOP draws the eigenvalues
INIT      = PARAMS.get('init','trapz')                  # start of the fit, 'trapz' or 'dmd'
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

def gmaxdiff(A,B):
	'''Largest absolute difference of two distributed arrays, over all ranks'''
	return pyLOM.utils.mpi_reduce(float(np.max(np.abs(np.asarray(A)-np.asarray(B)))) if np.size(A) else 0.,op='max',all=True)


## Synthetic data
rng = np.random.default_rng(0)
if CASE == 'latent':
	St, dt, ntr, nfc, d = 0.17, 0.1, 100, 51, 2
	t     = np.arange(ntr+nfc)*dt
	Zc    = np.vstack([np.cos(2*np.pi*St*t) + 0.15*np.cos(4*np.pi*St*t),
	                   np.sin(2*np.pi*St*t) + 0.15*np.sin(4*np.pi*St*t)])
	Z     = Zc + 0.05*rng.standard_normal(Zc.shape)
	X     = np.ascontiguousarray(pyLOM.DMD.hankel(Z[:,:ntr],d).astype(DTYPE))
	ttr   = None
	proj  = False
	nrows = X.shape[0]
	ptable = pyLOM.PartitionTable.new(1,nrows,nrows)
else:
	nx, dt, ntr, nfc, d = 3000, 0.05, 120, 40, 1
	x     = np.linspace(0,15,nx)
	# Training instants: equispaced, or random in the same interval; forecast instants equispaced after it
	ttr   = np.sort(np.concatenate([[0.],rng.uniform(0,(ntr-1)*dt,ntr-1)])) if UNEVEN else np.arange(ntr)*dt
	t     = np.concatenate([ttr,np.arange(ntr,ntr+nfc)*dt])
	g1    = 0.05 if GROW else -0.05
	Zc    = np.sin(np.outer(x,np.ones_like(t)) - t)*np.exp(g1*t) + 0.5*np.sin(0.4*np.outer(x,np.ones_like(t)) - 3.7*t)*np.exp(-0.2*t)
	Z     = Zc + 0.05*rng.standard_normal(Zc.shape)
	istart, iend = pyLOM.utils.worksplit(0,nx,pyLOM.utils.MPI_RANK)
	Zc    = Zc[istart:iend]
	X     = np.ascontiguousarray(Z[istart:iend,:ntr].astype(DTYPE))
	proj  = True
	ptable = pyLOM.PartitionTable.new(pyLOM.utils.MPI_SIZE,nx,nx)
steps  = t/dt # time in steps of dt from the first snapshot
X_mean = pyLOM.math.temporal_mean(X) if RMEAN else None


## Optimized DMD or BOP-DMD
kw = dict(dt=dt,t=ttr,remove_mean=RMEAN,proj=proj,eig_constraints=CONS,real_eig_limit=LIMIT,varpro=dict(tol=TOL),init=INIT)
if KIND == 'bop':
	muReal,muImag,Phi,bJov,stats = pyLOM.DMD.runBOP(X,RANK,ntrials=NTRIALS,trial_size=0.6,seed=SEED,remove_bad_bags=BADBAGS,**kw)
else:
	muReal,muImag,Phi,bJov = pyLOM.DMD.runOpt(X,RANK,**kw)
	stats = None
delta, omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)
X_DMD = pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,steps,X_mean=X_mean,d=d)
n     = X_DMD.shape[1]


## Save and load back
fname = os.path.join(OUTDIR,'results.h5')
pyLOM.DMD.save(fname,muReal,muImag,Phi,bJov,ptable,stats=stats)
loaded = pyLOM.DMD.load(fname,vars=['Phi','mu','bJov'] + (['stats'] if KIND == 'bop' else []),ptable=ptable)
diff   = max(gmaxdiff(loaded[0],Phi),gmaxdiff(loaded[1],muReal),gmaxdiff(loaded[2],muImag),gmaxdiff(loaded[3],bJov))
if KIND == 'bop':
	st   = loaded[4]
	diff = max([diff,gmaxdiff(st['Phi_std'],stats['Phi_std'])] + [gmaxdiff(st[k],stats[k]) for k in ('alpha','alpha_std','alphaReal_std','alphaImag_std','b_std','alpha_trials','b_trials')]
	           + [abs(st[k]-stats[k]) for k in ('dt','ntrials','nconverged','seed')])


## Testsuite output
pyLOM.pprint(0,'TSUITE error  =',grelerr(X_DMD[:,:ntr],Zc[:,:ntr]),grelerr(X_DMD[:,ntr:n],Zc[:,ntr:n]))
pyLOM.pprint(0,'TSUITE delta  =',delta.min(),delta.max(),delta.mean())
pyLOM.pprint(0,'TSUITE omega  =',np.abs(omega).min(),np.abs(omega).max(),np.abs(omega).mean())
pyLOM.pprint(0,'TSUITE mu     =',np.hypot(muReal,muImag).min(),np.hypot(muReal,muImag).max())
# Absolute values: min and max of a complex array may pick either member of a conjugate pair
pyLOM.pprint(0,'TSUITE Phi    =',*gstats(np.abs(Phi)))
pyLOM.pprint(0,'TSUITE bJov   =',np.abs(bJov).min(),np.abs(bJov).max(),np.abs(bJov).mean())
pyLOM.pprint(0,'TSUITE X_DMD  =',*gstats(X_DMD))
pyLOM.pprint(0,'TSUITE load   =',diff)
if KIND == 'bop':
	mean, var = pyLOM.DMD.forecastBOP(Phi,bJov,stats,steps[ntr:],X_mean=X_mean,d=d,draw=DRAW,seed=SEED)
	# The same forecast from the loaded results
	mean2, var2 = pyLOM.DMD.forecastBOP(loaded[0],loaded[3],loaded[4],steps[ntr:],X_mean=X_mean,d=d,draw=DRAW,seed=SEED)
	pyLOM.pprint(0,'TSUITE astd   =',stats['alphaReal_std'].mean(),stats['alphaImag_std'].mean(),stats['alpha_std'].mean())
	pyLOM.pprint(0,'TSUITE bstd   =',stats['b_std'].min(),stats['b_std'].max(),stats['b_std'].mean())
	pyLOM.pprint(0,'TSUITE Phistd =',*gstats(stats['Phi_std']))
	# The trials of each mode average to its eigenvalue
	pyLOM.pprint(0,'TSUITE trials =',stats['alpha_trials'].shape[0],stats['nconverged'],np.abs(stats['alpha_trials'].mean(axis=0)-stats['alpha']).max())
	pyLOM.pprint(0,'TSUITE fmean  =',grelerr(mean,Zc[:,ntr:ntr+mean.shape[1]]),*gstats(mean))
	pyLOM.pprint(0,'TSUITE fstd   =',*gstats(np.sqrt(var)))
	pyLOM.pprint(0,'TSUITE fload  =',max(gmaxdiff(mean2,mean),gmaxdiff(var2,var)))
if INIT == 'dmd':
	# One of every 10 snapshots without noise, one iteration
	muR, muI = pyLOM.DMD.runOpt(np.ascontiguousarray(Zc[:,:ntr:10]),4,dt=10*dt,init=INIT,varpro=dict(maxiter=1))[:2]
	exact    = np.exp(10*dt*np.array([g1+1j,g1-1j,-0.2+3.7j,-0.2-3.7j]))
	pyLOM.pprint(0,'TSUITE init   =',int(np.abs(exact[:,None]-(muR+1j*muI)[None,:]).min(axis=1).max() < 1e-6))
pyLOM.pprint(0,'TSUITE bits   =',*[np.finfo(a.dtype).bits for a in (muReal,Phi,bJov,delta,X_DMD)])


## Plots of the uncertainty of BOP-DMD
if KIND == 'bop' and pyLOM.utils.is_rank_or_serial(0):
	fig,_ = pyLOM.DMD.eigenvalueUncertainty(stats)
	fig.savefig(os.path.join(OUTDIR,'eigenvalueUncertainty.png'),dpi=100)
	fig,_ = pyLOM.DMD.eigenvalueHistogram(stats,mode=1)
	fig.savefig(os.path.join(OUTDIR,'eigenvalueHistogram.png'),dpi=100)


## Show and print timings
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
