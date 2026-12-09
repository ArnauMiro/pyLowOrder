#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Python interface for SPOD.
#
# Last rev: 02/09/2022
from __future__ import print_function

import numpy as np
import scipy

from ..utils.gpu import cp, gpu_to_cpu, cpu_to_gpu
from ..vmmath    import temporal_mean, subtract_mean, tsqr_svd, hammwin, vecmat
from ..utils     import cr_nvtx as cr, cr_nvtx_block, raiseError


def _fft(Xf, winWeight, nDFT, nf):
	fft = cp.fft.fft2 if type(Xf) is cp.ndarray else scipy.fft.fft2
	return (winWeight/nDFT)*fft(Xf,axes=(-1,))[:,:nf]


## SPOD run method
@cr('SPOD.run')
def run(X:np.ndarray, t:np.ndarray, nDFT:int=0, nolap:int=0, remove_mean:bool=True, W:np.ndarray=None, complex:bool=False):
	r'''
	Spectral proper orthogonal decomposition (Welch method) of a snapshot matrix.

	The rows of X (points times components) are distributed over the MPI ranks;
	the snapshots are the columns, equispaced in time. The frequencies are sorted
	by the energy of their first mode, from the largest.

	Args:
		X (np.ndarray): Local rows of the snapshot matrix (M,N).
		t (np.ndarray): Instants of the snapshots (N,).
		nDFT (int, optional): Number of snapshots of each block; 0 takes the largest power of 2 not above N/10 (default: ``0``).
		nolap (int, optional): Number of snapshots shared by consecutive blocks; 0 takes half of nDFT (default: ``0``).
		remove_mean (bool, optional): Subtract the temporal mean before the decomposition (default: ``True``).
		W (np.ndarray, optional): Local rows of the diagonal of the inner product weight matrix (M,); no weighting when None (default: ``None``).
		complex (bool, optional): Return the complex modes instead of their real part (default: ``False``).

	Returns:
<<<<<<< HEAD
		[(np.ndarray), (np.ndarray), (np.ndarray)]: where the first array is L, the modal energy spectra, the second array is  P, SPOD modes, whose spatial dimensions are identical to those of X and finally f is the frequency vectors
	''' 
	# Check if the input has any error or inconsistency
	if (np.shape(t)[0] < 2):
		raiseError("In SPOD.run: Invalid time array.")
	dt  = t[1] - t[0]

	if (dt <= 0):
		raiseError("In SPOD.run: Invalid time array.")

	for i in range(1, np.shape(t)[0]):
		if (np.abs(t[i] - t[i - 1] - dt) > dt * 1E-5):
			raiseError("In SPOD.run: The time array is not equispaced.")
	
	cnp = cp if type(X) is cp.ndarray else np
	M,N = X.shape
	cdtype = np.complex128 if X.dtype is np.double else np.complex64
=======
		tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Modal energy L (nf,nBlks), local rows of the modes P (M*nBlks,nf), complex if ``complex`` is True and their real part otherwise, with the M rows of block b in rows b*M to (b+1)*M - 1, frequencies f (nf,) and block expansion coefficients A (nBlks*nBlks,nf), complex, where row r*nBlks + b pairs mode r with block b. The columns of P, A and L are sorted as f. A is needed by :func:`reconstruct`.
	'''
	cnp = cp if type(X) is cp.ndarray else np
	M,N = X.shape
	dt  = t[1] - t[0]
	cdtype = np.complex128 if X.dtype == np.double else np.complex64

	# Inner-product weight matrix W (given by its diagonal); it is the
	# user's responsibility to provide a valid weight vector
	W_sqrt = None if W is None else cnp.sqrt(W)
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	
	if nDFT == 0:
		nDFT = int(np.power(2,np.floor(np.log2(N/10))))
	window = cpu_to_gpu(hammwin(nDFT))
	if nolap == 0:
		nolap = int(np.floor(nDFT/2))

	if (N <= nolap or nDFT <= nolap):
		raiseError(
			"In SPOD.run: Invalid combination of nDFT and nolap parameters")

	nBlks = int(np.floor((N-nolap)/(nDFT-nolap)))
<<<<<<< HEAD

=======
	# The SVD of each frequency uses TSQR on the (M,nBlks) block
	if 0 < M < nBlks: raiseError(f'SPOD needs at least as many rows as blocks on each rank with rows, but this rank has {M} rows and {nBlks} blocks. Use fewer ranks, or a larger nDFT.')
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	# Correction for FFT window gain
	winWeight = 1/np.mean(window)

	# Remove temporal mean
	if remove_mean:
		with cr_nvtx_block('SPOD.temporal_mean'):
			X_mean = temporal_mean(X)
			Y      = subtract_mean(X, X_mean)
	else:
		Y = X.copy()

	# Energy norm: scale the data by the square root of the diagonal of W
	# so that the plain SVD below yields the modal energies in the W inner product
	if W_sqrt is not None:
		Y = Y*W_sqrt[:,None]

	# Set frequency axis
<<<<<<< HEAD
	f  = cnp.arange(np.ceil(nDFT / 2) + 1) / dt / nDFT
	nf = f.shape[0]

	if (nf == 0):
		raiseError(
			"In SPOD.run: Invalid combination of nDFT and nolap parameters")

=======
	# One-sided spectrum: nDFT//2 + 1 frequencies, in the precision of the data
	nf = nDFT//2 + 1
	f  = cnp.arange(nf,dtype=X.dtype) / dt / nDFT
	# Interior bins, doubled in the one-sided spectrum: all but f = 0 and,
	# for an even nDFT, the Nyquist frequency
	iend = nf if nDFT % 2 else nf-1
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	qk = cnp.zeros((M,nf),cdtype)
	Q  = cnp.zeros((M*nf,nBlks),cdtype)
	with cr_nvtx_block('SPOD.fft'):
		for iblk in range(nBlks):
			# Get time index for present block
			i0 = iblk*(nDFT - nolap)
			ix = np.arange(nDFT) + i0
			Xf = Y[:,ix].copy()*window
			qk[:, :]    = _fft(Xf, winWeight, nDFT, nf)
			qk[:,1:iend] *= 2
			Q[:, iblk]  = qk.reshape((M*nf), order='F')

	L  = cnp.zeros((nf,nBlks),X.dtype)
	P  = cnp.zeros((M*nBlks,nf),cdtype if complex else X.dtype)
	A  = cnp.zeros((nBlks*nBlks,nf),cdtype)
	with cr_nvtx_block('SPOD.SVD'):
		for ifreq, freq in enumerate(f):
			qf         = Q[ifreq*M:(ifreq+1)*M, :].copy()/cnp.sqrt(nBlks)
			U, S, V    = tsqr_svd(qf)
			Uf         = U.reshape((M*nBlks), order='F')
			P[:,ifreq] = Uf if complex else cnp.real(Uf)
			L[ifreq,:] = cnp.abs(S*S)
			# Store the block-wise expansion coefficients A = sqrt(nBlks)*diag(S)*VT,
			# so that the Fourier realizations verify Q = P*A (per frequency).
			# The rows of V are scaled by sqrt(nBlks)*S (vecmat); the scaling
			# vector is cast to the dtype of V as vecmat requires matching dtypes
			Af         = vecmat((cnp.sqrt(nBlks)*S).astype(V.dtype), V)
			A[:,ifreq] = Af.reshape((nBlks*nBlks), order='C')

	# Recover the physical, W-orthonormal modes from the transformed ones
	if W_sqrt is not None:
		P = P/cnp.tile(W_sqrt,nBlks)[:,None]

	with cr_nvtx_block('SPOD.sort'):
		order = cnp.argsort(L[:,0],kind='stable')[::-1] # stable, as the compiled version
		P = P[:, order]
		f = f[order]
		L = L[order,:]
		A = A[:, order]
	  
	return L, P, f, A


## SPOD reconstruct method
@cr('SPOD.reconstruct')
def reconstruct(P:np.ndarray, A:np.ndarray, f:np.ndarray, nDFT:int=0, nolap:int=0, nmod:int=-1, freqs=None, fmin=None, fmax=None) -> np.ndarray:
	r'''
	Reconstruct the flow given the SPOD decomposition matrices P and A
	returned by :func:`SPOD.run` with ``complex=True``. The reconstruction
	inverts the windowed Fourier transform block by block, using the
	window-weighted average of equation (A1) in Nekkanti & Schmidt,
	JFM 926, A26, 2021 in the overlapping regions.

	Args:
		P (np.ndarray): of size (M*nBlks,nc), the complex SPOD modes; nc can be smaller than nf, e.g. when they were loaded with ``nmod``, and then they are the first nc columns.
		A (np.ndarray): of size (nBlks*nBlks,nc), the block-wise SPOD expansion coefficients, with the same columns as P.
		f (np.ndarray): of size (nf,), the full frequency vector returned by ``run``, whose first nc entries are the frequencies of the columns of P and A (energy-sorted); it is used to recover the natural frequency bin of each column.
		nDFT (int, optional): number of points in each window (0 will infer it from the number of frequencies nf, assuming an even window size as used by ``run``).
		nolap (int, optional): number of overlapping snapshots between windows (0 will set the default value of ``run``: 50% nDFT).
		nmod (int, optional): number of modes (ranks) used in the reconstruction; by default all modes are used (default, ``-1``).
		freqs (list, optional): 1-based positions of the frequencies to reconstruct, in the order of the frequency vector ``f`` (i. e. decreasing modal energy), as in :func:`SPOD.extract_modes`; a physical frequency f0 can be located with ``int(np.argmin(np.abs(f - f0))) + 1``. The band given by ``fmin``/``fmax`` and these positions are intersected (default ``None``, i. e. all frequencies).
		fmin (float, optional): minimum frequency of the band to reconstruct, in the same units as ``f``; the bound is inclusive, with a tiny tolerance absorbing the roundoff of the frequency axis (default ``None``, i. e. no lower bound).
		fmax (float, optional): maximum frequency of the band to reconstruct, in the same units as ``f``; the bound is inclusive, with a tiny tolerance absorbing the roundoff of the frequency axis (default ``None``, i. e. no upper bound).

	Returns:
		(np.ndarray): Reconstructed flow of size (M,nt), with nt = nDFT*nBlks-(nBlks-1)*nolap, with the temporal mean removed (as in ``run``).

	Note:
		Only the selected frequencies (columns of P and A) enter the reconstruction, which is equivalent to a band-pass filter of the reconstructed field.
	'''
	cnp = cp if type(P) is cp.ndarray else np
	# Number of blocks, points and columns of P and A (frequencies)
	nBlks = int(round(np.sqrt(A.shape[0])))
	M     = P.shape[0]//nBlks
	nc    = P.shape[1]
	# Natural frequency bin of each column of P and A: run sorts the
	# frequencies by decreasing modal energy, and the smallest positive
	# frequency is 1/(dt*nDFT), so the natural bin of a column is round(f/df)
	fa  = np.asarray(gpu_to_cpu(f),dtype=np.float64)
	idx = np.rint(fa/fa[fa>0].min()).astype(np.int64)
	# Default parameters, as in run
	if nDFT == 0:  nDFT  = 2*(fa.shape[0]-1)
	if nolap == 0: nolap = nDFT//2
	if nmod <= 0:  nmod  = nBlks
	# Size of the one-sided spectrum and its interior bins, doubled by run:
	# all but f = 0 and, for an even nDFT, the Nyquist frequency
	nf   = nDFT//2 + 1
	iend = nf if nDFT % 2 else nf-1
	# Frequency selection: positions are 1-based, as in extract_modes. Only
	# the selected columns of P and A enter the reconstruction, which is
	# equivalent to a band-pass filter of the reconstructed field; the full
	# frequency axis f is still needed to recover the natural frequency bin
	# of each column
	sel = np.ones(nc,dtype=bool)
	if freqs is not None:
		fsel = np.zeros(nc,dtype=bool)
		fsel[np.asarray(freqs,dtype=np.int64)-1] = True
		sel &= fsel
	# Inclusive bounds with a tiny relative tolerance, a few roundoffs of the
	# precision of f, absorbing the roundoff of the frequency axis
	# (e.g. a stored 10.000000000000002)
	tol = 8*np.finfo(f.dtype).eps
	if fmin is not None: sel &= fa[:nc] >= fmin - tol*np.abs(fmin)
	if fmax is not None: sel &= fa[:nc] <= fmax + tol*np.abs(fmax)
	cols = np.nonzero(sel)[0]
	bins = cnp.asarray(idx[cols]) # natural bin of each selected column
	cols = cnp.asarray(cols)
	nt = nDFT*nBlks - (nBlks-1)*nolap

	# Hamming window and gain, as in run
	window    = cpu_to_gpu(hammwin(nDFT).astype(P.real.dtype))
	winWeight = 1/cnp.mean(window)
	fact      = winWeight/nDFT

	X     = cnp.zeros((M,nt),P.real.dtype)
	wGlob = cnp.zeros((nt,),P.real.dtype)
	for b in range(nBlks):
		# Time index for present block
		i0 = b*(nDFT - nolap)
		if i0 + nDFT > nt: i0 = nt - nDFT
		# Weight of the present block in the window-weighted average of the
		# overlapping segments (eq. A1 in Nekkanti & Schmidt, JFM 926, A26, 2021)
		wprev = wGlob[i0:i0+nDFT]
		alpha = cnp.where(wprev != 0, window/(wprev + window), cnp.ones_like(window))
		# Reconstruct the Fourier realization of the block: Q = P*A, where the
		# mode rank r+1 occupies rows M*r...M*(r+1)-1 of P and row r*nBlks+b of A
		# (same flat layout as the compiled kernel)
		Qb  = cnp.zeros((M,cols.shape[0]),P.dtype)
		for r in range(nmod):
			Qb += P[M*r:M*(r+1),cols]*A[r*nBlks+b,cols]
		# Scatter the energy-sorted columns to their natural frequency bins
		Qbn = cnp.zeros((M,nf),P.dtype)
		Qbn[:,bins] = Qb
		# Undo the doubling of the interior bins of the one-sided spectrum
		Qbn[:,1:iend] *= 0.5
		# Complete the spectrum by conjugate symmetry (real signal)
		Qf = cnp.concatenate((Qbn,cnp.conj(Qbn[:,nDFT-nf:0:-1])),axis=1)
		# Inverse FFT and window division
		xblk = cnp.real(cnp.fft.ifft(Qf/fact,axis=1))/window[None,:]
		# Weighted overlap-add
		X[:,i0:i0+nDFT]   = alpha[None,:]*xblk + (1-alpha[None,:])*X[:,i0:i0+nDFT]
		wGlob[i0:i0+nDFT] = wprev + window

	return X
