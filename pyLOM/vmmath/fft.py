#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - FFT.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np, scipy, nfft

from .maths  import conj
from ..utils import cr_nvtx as cr


@cr('math.hammwin')
def hammwin(N:int) -> np.ndarray:
	r'''
	Hamming windowing

	Args:
		N (int): Number of steps.

	Returns:
		numpy.ndarray: Hamming windowing.
	'''
	return np.transpose(0.54-0.46*np.cos(2*np.pi*np.arange(N)/(N-1)))

@cr('math.fft')
def fft(t:np.ndarray,y:np.ndarray,equispaced:bool=True) -> np.ndarray:
	r'''
	Compute the PSD of a signal y. For non equispaced time samples
	the nfft package is required.
	Non equispaced samples use the NFFT, which needs an even size: an odd
	signal is padded with one zero sample, so the frequency and PSD have
	n + n%2 values.

	Args:
		t (numpy.ndarray): time vector.
		y (numpy.ndarray): signal vector.
		equispaced (bool): whether the samples in the time vector are equispaced or not.

	Returns:
		numpy.ndarray: frequency.
		numpy.ndarray: power density spectra.
	'''
	if equispaced:
		ts = t[1] - t[0] # Sampling time
		# Compute sampling frequency
		f  = 1./ts/t.shape[0]*np.arange(t.shape[0],dtype=y.dtype)
		# Compute power spectra using fft
		yf = scipy.fft.fft(y)
	else:
		# NFFT needs an even size: an odd signal is padded with one zero sample,
		# so the frequency and PSD have ne = n + n%2 values
		n, ne = y.shape[0], y.shape[0] + y.shape[0]%2
		# The sample times are mapped to the nodes x in [-1/2,1/2) with a period T of ne
		# mean time steps, so equispaced samples give the nodes of the FFT, -1/2 + j/ne
		T  = (t[-1] - t[0])/(n-1)*ne
		x  = np.append(-0.5 + (t - t[0])/T, -0.5 + np.arange(n,ne)/ne)
		# Compute sampling frequency, from -ne/2/T to (ne/2-1)/T
		f  = ((np.arange(ne) - ne//2)/T).astype(y.dtype)
		# Compute power spectra using nfft
		yf = nfft.nfft_adjoint(x,np.append(y,np.zeros((ne-n,),dtype=y.dtype)),ne)
	ps = np.real(yf*conj(yf))/yf.shape[0] # np.abs(yf)/yf.shape[0]
	return f, ps