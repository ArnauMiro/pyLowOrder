#!/usr/bin/env python
#
# Example of the power spectral density of a signal, with equispaced
# and with non equispaced samples.
#
# Last revision: 17/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import matplotlib.pyplot as plt
import pyLOM


## Parameters
Fs = 1000.  # Sampling frequency
T  = 1/Fs   # Sampling period
L  = 1500   # Number of samples


## Build a noisy signal with tones at 50 and 120 Hz
rng = np.random.default_rng(0)
t = np.arange(L)*T
S = 0.7*np.sin(50*2.*np.pi*t) + np.sin(120*2.*np.pi*t)
X = S + 2*rng.standard_normal(t.size)

# The signal is the same on every rank: rank 0 analyses it
if pyLOM.utils.is_rank_or_serial(0):
	## Equispaced samples: FFT, frequencies from 0 to Fs
	f1,p1 = pyLOM.math.fft(t,X)
	half  = f1.size//2
	print('FFT: largest peaks at %s Hz'%np.sort(f1[np.argsort(p1[:half])[-2:]]))

	## Non equispaced samples: 1000 of the samples kept at random, NFFT
	keep  = np.sort(rng.choice(L,1000,replace=False))
	f2,p2 = pyLOM.math.fft(t[keep],X[keep],equispaced=False)
	pos   = f2 > 0
	print('NFFT: largest peaks at %s Hz'%np.sort(f2[pos][np.argsort(p2[pos])[-2:]]))

	## Plot
	fig, ax = plt.subplots(3,1,figsize=(8,12),dpi=100,facecolor='w',edgecolor='k',gridspec_kw={'hspace':0.25,'wspace':0.25})

	# Signal plot
	ax[0].plot(1000*t,X,'k')
	ax[0].set_xlim([0,50])
	ax[0].set_xlabel('time [msec]')
	ax[0].set_ylabel('Y(t)')

	# FFT spectrum plot
	ax[1].plot(f1[:half],p1[:half],'k')
	ax[1].set_xlim([0,150])
	ax[1].set_xlabel('f [Hz]')
	ax[1].set_ylabel('PSD, equispaced samples')

	# NFFT spectrum plot
	ax[2].plot(f2[pos],p2[pos],'k')
	ax[2].set_xlim([0,150])
	ax[2].set_xlabel('f [Hz]')
	ax[2].set_ylabel('PSD, non equispaced samples')


pyLOM.cr_info()
pyLOM.show_plots()
