#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# POD plotting utilities.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np
import matplotlib.pyplot as plt

from ..vmmath      import fft
from ..utils       import gpu_to_cpu


def plotMode(V:np.ndarray,t:np.ndarray,modes:np.ndarray=np.array([1],np.int32),fftfun:object=fft,scale_freq:np.double=1.,fig:plt.figure=None,ax:plt.axes=None):
	r'''
	Plot the temporal coefficient and the power spectrum of some modes.

	Each mode gets its own figure with two axes.

	Args:
		V (np.ndarray): Temporal coefficients (K,N).
		t (np.ndarray): Instants of the snapshots (N,).
		modes (np.ndarray, optional): Modes to plot, from 1 (default: ``[1]``).
		fftfun (callable, optional): Function that returns the frequencies and the power spectrum of a signal, with the signature of math.fft (default: ``math.fft``).
		scale_freq (float, optional): Factor that multiplies the frequencies, for example to plot a Strouhal number (default: ``1``).
		fig (list, optional): Figures to draw in, one per mode; new ones are created when None (default: ``None``).
		ax (list, optional): Pairs of axes to draw in, one pair per mode; new ones are created when None (default: ``None``).

	Returns:
		tuple[list, list]: Figures and pairs of axes, one per mode.
	'''
	V = gpu_to_cpu(V)
	# New lists on every call: a [] default would be shared by every call
	fig = [] if fig is None else fig
	ax  = [] if ax  is None else ax
	for imode, mode in enumerate(modes):
		if len(fig) < imode + 1:
			fig.append( plt.figure(figsize=(8,6),dpi=100) )
		if len(ax) < imode + 1:
			ax.append( fig[imode].subplots(2,1,gridspec_kw = {'hspace':0.5}) )
		fig[imode].suptitle('Mode %d'%(mode-1))
	   	# Plot the temporal evolution of the mode
		ax[imode][0].plot(t,V[mode-1,:],'b')
		ax[imode][0].set_title('Temporal mode')
		# Plot frequency representation of the mode
		if V.shape[1] % 2 == 0:
			freq,psd = fftfun(t,V[mode-1,:],equispaced=False)
		else:
			freq,psd = fftfun(t[:-1],V[mode-1,:-1],equispaced=False)
		freq *= scale_freq
		#L = int(np.floor(freq.shape[0]/2))
		ax[imode][1].plot(freq,psd, 'b')
		ax[imode][1].set_title('Power Spectrum')
		ax[imode][1].set_xlabel('St')
		ax[imode][1].set_xlim([0,1])
	return fig, ax

def plotEnergy(S,fig=None,ax=None):
	r'''
	Plot the cumulative energy of the modes, sum(S[:k]^2)/sum(S^2).

	Args:
		S (np.ndarray): Singular values (K,).
		fig (matplotlib.figure.Figure, optional): Figure to draw in; a new one is created when None (default: ``None``).
		ax (matplotlib.axes.Axes, optional): Axes to draw in; new ones are created when None (default: ``None``).

	Returns:
		tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and axes of the plot.
	'''
	S = gpu_to_cpu(S)
	# Build figure and axes
	if fig is None:
		fig = plt.figure(figsize=(8,6),dpi=100)
	if ax is None:
		ax = fig.add_subplot(1,1,1)
	# Plot accumulated residual
	ax.plot(np.arange(1,S.shape[0]+1),np.cumsum(S**2)/np.sum(S**2),'bo')
	# Set labels
	ax.set_ylabel(r'Energy')
	ax.set_xlabel(r'Modes')
	# Return
	return fig, ax