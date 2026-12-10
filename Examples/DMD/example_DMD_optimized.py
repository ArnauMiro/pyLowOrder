#!/usr/bin/env python
#
# Example of optimized DMD (DMD.runOpt) and BOP-DMD (DMD.runBOP) on a wide
# matrix, such as the latent space of an autoencoder, with measurement noise.
# Exact DMD (DMD.run) is biased by the noise; the optimized DMD fits all the
# snapshots at once (Askham and Kutz 2018) and BOP-DMD adds the uncertainty of
# the fit by bagging (Sashidhar and Kutz 2022). The matrix is small, so the fit
# uses every row (proj=False, serial only).
#
# The signal is a sum of oscillations with zero mean over whole periods only,
# so the mean of the training window is not removed: removing it would leave a
# constant offset that no oscillating mode can represent.
#
# The example also saves the BOP-DMD results with their statistics, runs the
# probabilistic forecast from the saved file and plots the uncertainty of the
# eigenvalues.
#
# Last revision: 10/12/2026
from __future__ import print_function, division

import os, numpy as np
import matplotlib.pyplot as plt
import pyLOM


## Parameters
ST     = 0.17  # Strouhal number of the fundamental
DT     = 0.1   # time step
NTRAIN = 100   # training snapshots
NFORE  = 51    # forecast snapshots
NOISE  = 0.05  # standard deviation of the noise
DELAYS = 2     # number of delays of the embedding
NMODES = 4     # DMD modes: one pair per frequency
OUTDIR = 'out' # folder of the saved results


## Synthetic latent signal: 2 rows, a fundamental and a harmonic, plus noise
t  = np.arange(NTRAIN+NFORE)*DT
L  = np.vstack([np.cos(2*np.pi*ST*t) + 0.15*np.cos(4*np.pi*ST*t),
                np.sin(2*np.pi*ST*t) + 0.15*np.sin(4*np.pi*ST*t)])
Ln = L + NOISE*np.random.default_rng(0).standard_normal(L.shape)
H  = pyLOM.DMD.hankel(np.ascontiguousarray(Ln[:,:NTRAIN]),DELAYS)


## Exact DMD, optimized DMD and BOP-DMD
results = {
	'exact DMD'     : pyLOM.DMD.run(H,NMODES,remove_mean=False,method='svd'),
	'optimized DMD' : pyLOM.DMD.runOpt(H,NMODES,dt=DT,remove_mean=False,proj=False),
}
muReal,muImag,Phi,bJov,stats = pyLOM.DMD.runBOP(H,NMODES,dt=DT,remove_mean=False,proj=False,ntrials=100,trial_size=0.6,seed=1)
results['BOP-DMD'] = (muReal,muImag,Phi,bJov)
# Eigenvalue constraints are optional: e.g. eig_constraints=('conjugate_pairs',)
# or ('conjugate_pairs','stable'); 'imag' makes every mode neutral.


## Reconstruction and forecast: the time counts steps of DT from the first snapshot
steps = np.arange(NTRAIN+NFORE)
err   = lambda A,B: np.linalg.norm(A-B)/np.linalg.norm(B)
for name, (mR,mI,P,b) in results.items():
	delta, omega = pyLOM.DMD.frequency_damping(mR,mI,DT)
	Lrec = pyLOM.DMD.forecast(P,mR,mI,b,steps,d=DELAYS)
	pyLOM.pprint(0,'%-14s St = %s, forecast error against the clean signal: %.3f'%(name,np.round(np.sort(omega[omega > 0])/(2*np.pi),4),err(Lrec[:,NTRAIN:],L[:,NTRAIN:Lrec.shape[1]])))
pyLOM.pprint(0,'Standard deviation of the BOP-DMD eigenvalues:',np.round(stats['alpha_std'],5))


## Save the BOP-DMD results with their statistics and load them back
# The latent space has no mesh: a partition table with one partition holds its rows
os.makedirs(OUTDIR,exist_ok=True)
ptable = pyLOM.PartitionTable.new(1,H.shape[0],H.shape[0])
pyLOM.DMD.save(os.path.join(OUTDIR,'bopdmd.h5'),muReal,muImag,Phi,bJov,ptable,stats=stats)
Phi_l,muReal_l,muImag_l,bJov_l,stats_l = pyLOM.DMD.load(os.path.join(OUTDIR,'bopdmd.h5'),vars=['Phi','mu','bJov','stats'],ptable=ptable)


## Probabilistic forecast from the loaded results: mean and variance over draws of the eigenvalues and amplitudes
mean, var = pyLOM.DMD.forecastBOP(Phi_l,bJov_l,stats_l,steps,d=DELAYS,draw='paper',seed=2)


## Plots
n = mean.shape[1]
fig, ax = plt.subplots(2,1,figsize=(8,5),sharex=True)
for i in range(2):
	ax[i].plot(t,Ln[i],'.',color='gray',ms=3,label='noisy signal')
	ax[i].plot(t,L[i],'k',label='clean signal')
	ax[i].plot(t[:n],mean[i],'r--',label='BOP-DMD mean')
	ax[i].fill_between(t[:n],mean[i]-2*np.sqrt(var[i]),mean[i]+2*np.sqrt(var[i]),color='r',alpha=0.2,label='2 std')
	ax[i].axvline(t[NTRAIN],color='gray',lw=0.5)
	ax[i].set_ylabel('latent %d'%(i+1))
ax[0].legend(ncol=2)
ax[1].set_xlabel('t')
pyLOM.DMD.ritzSpectrum(muReal,muImag)
# Eigenvalues of every trial with their 95% confidence ellipses, and the histograms of the first mode
pyLOM.DMD.eigenvalueUncertainty(stats_l)
pyLOM.DMD.eigenvalueHistogram(stats_l,mode=1)
pyLOM.cr_info()
plt.show()
