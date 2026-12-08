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
from .cfuncs     cimport real, real_complex, USE_FFTW3, c_sfft, c_dfft, c_snfft, c_dnfft, c_dhammwin, c_cifft1D, c_zifft1D
from ..utils.cr   import cr

@cr('math.hammwin')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def hammwin(int N):
	r'''
	Hamming window.

	Args:
		N (int): Number of samples.

	Returns:
		np.ndarray: Window weights (N,).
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

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _cifft(np.complex64_t[:] y):
	'''
	Compute the inverse fft of a complex signal y
	'''
	cdef int n = y.shape[0]
	cdef np.ndarray[np.complex64_t,ndim=1] out = np.zeros((n,), dtype=np.complex64)
	cdef int ii
	c_cifft1D(&out[0],&y[0],n)
	# Normalize the backward transform to match numpy's ifft
	for ii in range(n):
		out[ii] = out[ii]/n
	return out

@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def _zifft(np.complex128_t[:] y):
	'''
	Compute the inverse fft of a complex signal y
	'''
	cdef int n = y.shape[0]
	cdef np.ndarray[np.complex128_t,ndim=1] out = np.zeros((n,), dtype=np.complex128)
	cdef int ii
	c_zifft1D(&out[0],&y[0],n)
	# Normalize the backward transform to match numpy's ifft
	for ii in range(n):
		out[ii] = out[ii]/n
	return out

@cr('math.ifft')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def ifft(real_complex[:] y):
	r'''
	Compute the inverse FFT of a complex signal y, normalized as in
	numpy.fft.ifft.

	Args:
		y (numpy.ndarray): complex signal vector.

	Returns:
		numpy.ndarray: inverse discrete Fourier transform of y.
	'''
	# Ensure C-contiguous input (C routines assume a dense layout)
	y = np.ascontiguousarray(y)

	if real_complex is np.complex128_t:
		return _zifft(y)
	else:
		return _cifft(y)

@cr('math.fft')
@cython.initializedcheck(False)
@cython.boundscheck(False) # turn off bounds-checking for entire function
@cython.wraparound(False)  # turn off negative index wrapping for entire function
@cython.nonecheck(False)
@cython.cdivision(True)    # turn off zero division check
def fft(real[::1] t, real[::1] y, int equispaced=True):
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
	if real is double:
		return _dfft(t,y,equispaced)
	else:
		return _sfft(t,y,equispaced)