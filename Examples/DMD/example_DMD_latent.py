#!/usr/bin/env python
#
# Example of DMD on a wide matrix, such as the latent space of an autoencoder:
# few rows and many snapshots. The TSQR of DMD.run needs at least as many rows
# as snapshots, so this example uses method='svd' (serial only). A time delay
# embedding (DMD.hankel) adds rows, so DMD can find more frequencies than half
# the number of latent variables, and DMD.forecast predicts the next snapshots.
#
<<<<<<< HEAD
# The temporal mean is not removed: the training window does not hold a whole
# number of periods, so removing its mean would leave a constant offset in the
# signal, and a wide matrix has no spare rank for the mode that would carry it.
# Without mean removal the four modes reproduce the signal exactly.
#
# Last revision: 10/12/2026
from __future__ import print_function, division
=======
# Last revision: 14/12/2026
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041

import numpy as np
import matplotlib.pyplot as plt
import pyLOM


## Parameters
ST     = 0.17  # Strouhal number of the fundamental
DT     = 0.1   # time step
NTRAIN = 100   # training snapshots
NFORE  = 51    # forecast snapshots
DELAYS = 2     # number of delays of the embedding
NMODES = 4     # DMD modes: one pair per frequency


## Synthetic latent signal: 2 rows, a fundamental and a harmonic
t = np.arange(NTRAIN+NFORE)*DT
L = np.vstack([np.cos(2*np.pi*ST*t) + 0.15*np.cos(4*np.pi*ST*t),
               np.sin(2*np.pi*ST*t) + 0.15*np.sin(4*np.pi*ST*t)])
Ltrain = np.ascontiguousarray(L[:,:NTRAIN])


## Time delay embedding: (2,NTRAIN) to (2*DELAYS,NTRAIN-DELAYS+1)
H = pyLOM.DMD.hankel(Ltrain,DELAYS)


## Run DMD with the LAPACK SVD, since H is wide
<<<<<<< HEAD
=======
# The mean is kept: removing it reduces DMD to a temporal DFT, which cannot
# represent the oscillations exactly over a window that is not a whole number of periods
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
muReal,muImag,Phi,bJov = pyLOM.DMD.run(H,NMODES,remove_mean=False,method='svd')
delta, omega = pyLOM.DMD.frequency_damping(muReal,muImag,DT)
pyLOM.pprint(0,'Strouhal numbers:',np.sort(omega[omega > 0])/(2*np.pi))


## Reconstruction and forecast
<<<<<<< HEAD
# The time counts steps from the first training snapshot; no mean to add back
=======
# The time counts steps from the first training snapshot
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
L_rec  = pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,np.arange(NTRAIN),d=DELAYS)
L_fore = pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,np.arange(NTRAIN,NTRAIN+NFORE),d=DELAYS)
err = lambda A,B: np.linalg.norm(A-B)/np.linalg.norm(B)
pyLOM.pprint(0,'Reconstruction error: %.3f, forecast error: %.3f'%(err(L_rec,Ltrain),err(L_fore,L[:,NTRAIN:])))


## Plots
fig, ax = plt.subplots(2,1,figsize=(8,5),sharex=True)
for i in range(2):
	ax[i].plot(t,L[i],'k',label='signal')
	ax[i].plot(t[:NTRAIN],L_rec[i],'b--',label='reconstruction')
	ax[i].plot(t[NTRAIN:],L_fore[i],'r--',label='forecast')
	ax[i].axvline(t[NTRAIN],color='gray',lw=0.5)
	ax[i].set_ylabel('latent %d'%(i+1))
ax[0].legend()
ax[1].set_xlabel('t')
pyLOM.DMD.ritzSpectrum(muReal,muImag)
pyLOM.cr_info()
plt.show()
