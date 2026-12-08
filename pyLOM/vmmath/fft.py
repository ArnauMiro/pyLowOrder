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
	Hamming window.

	Args:
		N (int): Number of samples.

	Returns:
		np.ndarray: Window weights (N,).
	'''
	return np.transpose(0.54-0.46*np.cos(2*np.pi*np.arange(N)/(N-1)))

@cr('math.fft')
def fft(t:np.ndarray,y:np.ndarray,equispaced:bool=True) -> np.ndarray:
	r'''
	Power spectral density of a signal.

	Non equispaced samples use the NFFT (nfft package), which needs an even
	size: an odd signal is padded with one zero sample, so the frequency and PSD
	then have n + 1 values.

	Args:
		t (np.ndarray): Time instants (n,).
		y (np.ndarray): Signal (n,).
		equispaced (bool, optional): Whether the time instants are equispaced (default: ``True``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Frequencies and power spectral density.
	'''
	if equispaced:
		ts = t[1] - t[0] # Sampling time
		# Compute sampling frequency
		f  = 1./ts/t.shape[0]*np.arange(t.shape[0],dtype=y.dtype)
		# Compute power spectra using fft
		yf = scipy.fft.fft(y)
	else:
<<<<<<< HEAD
		# Compute sampling frequency
		k_left = (t.shape[0]-1.)/2.
		f      = (np.arange(t.shape[0],dtype=y.dtype)-k_left)/t[-1]
		# Compute power spectra using fft
		x  = -0.5 + np.arange(t.shape[0],dtype=y.dtype)/t.shape[0]
		yf = nfft.nfft_adjoint(x,y,len(t))
	ps = np.real(yf*conj(yf))/y.shape[0] # np.abs(yf)/y.shape[0]
	return f, ps

@cr('math.ifft')
def ifft(y:np.ndarray) -> np.ndarray:
	r'''
	Compute the inverse FFT of a complex signal y, normalized as in
	numpy.fft.ifft.

	Args:
		y (numpy.ndarray): complex signal vector.

	Returns:
		numpy.ndarray: inverse discrete Fourier transform of y.
	'''
	return scipy.fft.ifft(y)
=======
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
		# nfft computes in double precision, the result keeps the precision of y
		yf = nfft.nfft_adjoint(x,np.append(y,np.zeros((ne-n,),dtype=y.dtype)),ne).astype(np.result_type(y.dtype,np.complex64),copy=False)
	ps = np.real(yf*conj(yf))/yf.shape[0] # np.abs(yf)/yf.shape[0]
	return f, ps
>>>>>>> 6d2d70ed04919f297aa3356dadac0892b09e8ec7
