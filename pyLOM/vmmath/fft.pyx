#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - FFT.
#
# Last rev: 27/10/2021

cimport cython
cimport numpy as np

import numpy as np

from libc.string cimport memcpy
from .cfuncs     cimport real, USE_FFTW3, c_sfft, c_dfft, c_snfft, c_dnfft, c_dhammwin
from ..utils.cr   import cr

@cr('math.hammwin')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def hammwin(int N):
	r'''
	Hamming windowing

	Args:
		N (int): Number of steps.

	Returns:
		numpy.ndarray: Hamming windowing.
	'''
	cdef np.ndarray[np.double_t,ndim=1] out = np.zeros((N,), dtype=np.double)
	c_dhammwin(&out[0],N)
	return out

def _nfft(t,y):
	'''
	Non equispaced FFT with the nfft package, for builds without FFTW.
	Same method as snfft and dnfft in src/fft.c: NFFT needs an even size, so an
	odd signal is padded with one zero sample, and the sample times are mapped to
	the nodes in [-1/2,1/2) with a period T of ne mean time steps.
	Return the frequency and PSD (ne = n + n%2 values, in double precision).
	'''
	import nfft
	cdef int n = y.shape[0], ne = n + n%2
	cdef double T = (t[n-1] - t[0])/(n-1)*ne
	x  = np.append(-0.5 + (t.astype(np.double) - t[0])/T, -0.5 + np.arange(n,ne)/ne)
	yf = nfft.nfft_adjoint(x,np.append(y.astype(np.double),np.zeros((ne-n,))),ne)
	return (np.arange(ne) - ne//2)/T, np.real(yf*np.conj(yf))/ne

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _sfft(float[::1] t, float[::1] y, int equispaced):
	'''
	Compute the fft of a signal y that is sampled at a
	constant timestep. Return the frequency and PSD
	'''
	cdef int n = y.shape[0], ne = n + n%2
	cdef float ts = t[1] - t[0]
	cdef np.ndarray[np.float32_t,ndim=1] f, PSD
	if equispaced:
		f   = np.zeros((n,), dtype=np.float32)
		PSD = np.zeros((n,), dtype=np.float32)
		memcpy(&f[0],&y[0],n*sizeof(float))
		c_sfft(&PSD[0],&f[0],ts,n)
	else:
		# NFFT needs an even size: an odd signal is padded with one zero sample,
		# so the frequency and PSD have ne = n + n%2 values
		if USE_FFTW3:
			f   = np.zeros((ne,), dtype=np.float32)
			PSD = np.zeros((ne,), dtype=np.float32)
			c_snfft(&PSD[0],&f[0],&y[0],&t[0],n)
		else:
			f, PSD = [v.astype(np.float32) for v in _nfft(np.asarray(t),np.asarray(y))]
	return f, PSD

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _dfft(double[::1] t, double[::1] y, int equispaced):
	'''
	Compute the fft of a signal y that is sampled at a
	constant timestep. Return the frequency and PSD
	'''
	cdef int n = y.shape[0], ne = n + n%2
	cdef double ts = t[1] - t[0]
	cdef np.ndarray[np.double_t,ndim=1] f, PSD
	if equispaced:
		f   = np.zeros((n,), dtype=np.double)
		PSD = np.zeros((n,), dtype=np.double)
		memcpy(&f[0],&y[0],n*sizeof(double))
		c_dfft(&PSD[0],&f[0],ts,n)
	else:
		# NFFT needs an even size: an odd signal is padded with one zero sample,
		# so the frequency and PSD have ne = n + n%2 values
		if USE_FFTW3:
			f   = np.zeros((ne,), dtype=np.double)
			PSD = np.zeros((ne,), dtype=np.double)
			c_dnfft(&PSD[0],&f[0],&y[0],&t[0],n)
		else:
			f, PSD = [v.astype(np.double) for v in _nfft(np.asarray(t),np.asarray(y))]
	return f, PSD

@cr('math.fft')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def fft(real[::1] t, real[::1] y, int equispaced=True):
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
	if real is double:
		return _dfft(t,y,equispaced)
	else:
		return _sfft(t,y,equispaced)