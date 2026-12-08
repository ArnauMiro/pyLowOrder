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
<<<<<<< HEAD
from ..vmmath    import temporal_mean, subtract_mean, tsqr_svd, hammwin, vecmat
from ..utils     import cr_nvtx as cr, cr_start, cr_stop
from ..utils.errors import raiseError
=======
from ..vmmath    import temporal_mean, subtract_mean, tsqr_svd, hammwin
from ..utils     import cr_nvtx as cr, cr_nvtx_block, raiseError
>>>>>>> 6d2d70ed04919f297aa3356dadac0892b09e8ec7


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
<<<<<<< HEAD
		X (np.ndarray): data matrix.
		t (np.ndarray): times at which the snapshots of X were collected
		nDFT (int, optional): number of points in each window (0 will set default value: ~10% nt)
		nolap (int, optional): number of overlap points between windows (0 will set default value: 50% nwin)
		remove_mean (bool, optional): whether or not to remove the mean flow (default, ``True``)
		W (np.ndarray, optional): 1D array with the diagonal of the inner-product weight matrix W
		complex (bool, optional): if ``True`` the modes are returned in their complex form, if ``False`` only their real part is stored (default, ``False``)

	Returns:
		[(np.ndarray), (np.ndarray), (np.ndarray), (np.ndarray)]: where the first array is L, the modal energy spectra, the second array is  P, SPOD modes (complex if ``complex`` is true, real otherwise), whose spatial dimensions are identical to those of X, the third array is f, the frequency vectors and the fourth array is A, the block-wise SPOD expansion coefficients (complex, of shape ``(nBlks*nBlks,nf)``; row ``r*nBlks+b`` pairs mode rank ``r+1`` with block ``b+1`` at each frequency, with the columns sorted by decreasing modal energy as in ``P``). ``A`` is required to reconstruct the flow with :func:`SPOD.reconstruct`.
	''' 
=======
		X (np.ndarray): Local rows of the snapshot matrix (M,N).
		t (np.ndarray): Instants of the snapshots (N,).
		nDFT (int, optional): Number of snapshots of each block; 0 takes the largest power of 2 not above N/10 (default: ``0``).
		nolap (int, optional): Number of snapshots shared by consecutive blocks; 0 takes half of nDFT (default: ``0``).
		remove_mean (bool, optional): Subtract the temporal mean before the decomposition (default: ``True``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Modal energy L (nf,nBlks), local rows of the real part of the modes P (M*nBlks,nf), with the M rows of block b in rows b*M to (b+1)*M - 1, and frequencies f (nf,).
	'''
>>>>>>> 6d2d70ed04919f297aa3356dadac0892b09e8ec7
	cnp = cp if type(X) is cp.ndarray else np
	# Ensure a C-contiguous buffer, as the compiled vmmath routines
	# assume a packed layout (strided views would be silently misread)
	X = cnp.ascontiguousarray(X)
	M,N = X.shape
	dt  = t[1] - t[0]
	cdtype = np.complex128 if X.dtype == np.double else np.complex64
<<<<<<< HEAD

	# Inner-product weight matrix W (given by its diagonal); it is the
	# user's responsibility to provide a valid weight vector
	W_sqrt = None if W is None else cpu_to_gpu(np.sqrt(np.ascontiguousarray(gpu_to_cpu(W),dtype=X.dtype)))
=======
>>>>>>> 6d2d70ed04919f297aa3356dadac0892b09e8ec7
	
	if nDFT == 0:
		nDFT = int(np.power(2,np.floor(np.log2(N/10))))
	window = cpu_to_gpu(hammwin(nDFT))
	if nolap == 0:
		nolap = int(np.floor(nDFT/2))
	nBlks = int(np.floor((N-nolap)/(nDFT-nolap)))
<<<<<<< HEAD
	# At least one block must fit in the record
	if nBlks < 1:
		raiseError('SPOD.run: number of blocks (%d) is lower than 1! At least nDFT (%d) snapshots are needed to fit one window, but the record has %d. Reduce nDFT/nolap.'%(nBlks,nDFT,N))
	# The block SVD (TSQR) requires nBlks <= M (spatial points)
	if nBlks > M:
		raiseError('SPOD.run: number of blocks (%d) exceeds the number of spatial points (%d)! Reduce nDFT/nolap to obtain fewer blocks.' % (nBlks,M))
=======
	# The SVD of each frequency uses TSQR on the (M,nBlks) block
	if 0 < M < nBlks: raiseError(f'SPOD needs at least as many rows as blocks on each rank with rows, but this rank has {M} rows and {nBlks} blocks. Use fewer ranks, or a larger nDFT.')
>>>>>>> 6d2d70ed04919f297aa3356dadac0892b09e8ec7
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
	f  = cnp.arange(np.ceil(nDFT / 2) + 1) / dt / nDFT
	nf = f.shape[0]
	qk = cnp.zeros((M,nf),cdtype)
	Q  = cnp.zeros((M*nf,nBlks),cdtype)
	with cr_nvtx_block('SPOD.fft'):
		for iblk in range(nBlks):
			# Get time index for present block
			i0 = iblk*(nDFT - nolap)
			ix = np.arange(nDFT) + i0
			Xf = Y[:,ix].copy()*window
			qk[:, :]    = _fft(Xf, winWeight, nDFT, nf)
			qk[:,1:-1] *= 2
			Q[:, iblk]  = qk.reshape((M*nf), order='F')

	L  = cnp.zeros((nf,nBlks),X.dtype)
<<<<<<< HEAD
	P  = cnp.zeros((M*nBlks,nf),cdtype if complex else X.dtype)
	A  = cnp.zeros((nBlks*nBlks,nf),cdtype)
	cr_start('SPOD.SVD',0)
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
	cr_stop('SPOD.SVD',0)

	# Recover the physical, W-orthonormal modes from the transformed ones
	if W_sqrt is not None:
		P = P/cnp.tile(W_sqrt,nBlks)[:,None]

	cr_start('SPOD.sort',0)
	order = cnp.argsort(L[:,0])[::-1]
	P = P[:, order]
	f = f[order]
	L = L[order,:]
	A = A[:, order]
	cr_stop('SPOD.sort',0)
=======
	P  = cnp.zeros((M*nBlks,nf),X.dtype)
	with cr_nvtx_block('SPOD.SVD'):
		for ifreq, freq in enumerate(f):
			qf         = Q[ifreq*M:(ifreq+1)*M, :].copy()/cnp.sqrt(nBlks)
			U, S, V    = tsqr_svd(qf)
			P[:,ifreq] = cnp.real(U.reshape((M*nBlks), order='F'))
			L[ifreq,:] = cnp.abs(S*S)

	with cr_nvtx_block('SPOD.sort'):
		order = cnp.argsort(L[:,0],kind='stable')[::-1] # stable, as the compiled version
		P = P[:, order]
		f = f[order]
		L = L[order,:]
>>>>>>> 6d2d70ed04919f297aa3356dadac0892b09e8ec7
	  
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
		P (np.ndarray): of size (M*nBlks,nf), the complex SPOD modes.
		A (np.ndarray): of size (nBlks*nBlks,nf), the block-wise SPOD expansion coefficients.
		f (np.ndarray): of size (nf,), the frequency vector returned by ``run``, in the same (energy-sorted) column order as P and A; it is used to recover the natural frequency bin of each column.
		nDFT (int, optional): number of points in each window (0 will infer it from the number of frequencies, assuming an even window size as used by ``run``).
		nolap (int, optional): number of overlapping snapshots between windows (0 will set the default value of ``run``: 50% nDFT).
		nmod (int, optional): number of modes (ranks) used in the reconstruction; by default all modes are used (default, ``-1``).
		freqs (list, optional): 1-based positions of the frequencies to reconstruct, in the order of the frequency vector ``f`` (i. e. decreasing modal energy), as in :func:`SPOD.extract_modes`; a physical frequency f0 can be located with ``int(np.argmin(np.abs(f - f0))) + 1``. The band given by ``fmin``/``fmax`` and these positions are intersected (default ``None``, i. e. all frequencies).
		fmin (float, optional): minimum frequency of the band to reconstruct, in the same units as ``f``; the bound is inclusive, with a tiny tolerance absorbing the roundoff of the frequency axis (default ``None``, i. e. no lower bound).
		fmax (float, optional): maximum frequency of the band to reconstruct, in the same units as ``f``; the bound is inclusive, with a tiny tolerance absorbing the roundoff of the frequency axis (default ``None``, i. e. no upper bound).

	Returns:
		(np.ndarray): Reconstructed flow of size (M,nt), with nt = nDFT*nBlks-(nBlks-1)*nolap, with the temporal mean removed (as in ``run``).

	Note:
		The frequency selection is applied by zeroing the columns of A of the frequencies that are not selected, which is equivalent to a band-pass filter of the reconstructed field.
	'''
	cnp = cp if type(P) is cp.ndarray else np
	# The complex modes are needed to retain the phase of the Fourier realizations
	if not (cnp.iscomplexobj(P) and cnp.iscomplexobj(A)):
		raiseError('SPOD.reconstruct: P and A must be complex! Re-run SPOD.run with complex=True.')
	# Ensure a C-contiguous buffer, as the compiled vmmath routines
	# assume a packed layout (strided views would be silently misread)
	P = cnp.ascontiguousarray(P)
	A = cnp.ascontiguousarray(A)
	if P.dtype != A.dtype:
		raiseError('SPOD.reconstruct: P (%s) and A (%s) must have the same dtype!'%(str(P.dtype),str(A.dtype)))
	if P.ndim != 2 or A.ndim != 2:
		raiseError('SPOD.reconstruct: P and A must be 2D arrays!')
	if A.shape[1] != P.shape[1]:
		raiseError('SPOD.reconstruct: P (%s) and A (%s) must have the same number of frequencies!'%(str(P.shape),str(A.shape)))
	# Number of blocks from the (square) expansion-coefficient matrix
	nBlks = int(round(np.sqrt(A.shape[0])))
	if nBlks < 1 or nBlks*nBlks != A.shape[0]:
		raiseError('SPOD.reconstruct: A must have a square number of rows (nBlks*nBlks), got %d!'%A.shape[0])
	if P.shape[0] % nBlks != 0:
		raiseError('SPOD.reconstruct: the number of rows of P (%d) must be a multiple of the number of blocks (%d)!'%(P.shape[0],nBlks))
	M  = P.shape[0]//nBlks
	nf = P.shape[1]
	# Recover the natural frequency bin of each column of P and A from the
	# frequency axis: run sorts the frequencies by decreasing modal energy,
	# and the smallest positive frequency is 1/(dt*nDFT), so that the natural
	# bin of a column is round(f/df)
	if cnp.iscomplexobj(f):
		raiseError('SPOD.reconstruct: f must be a real array!')
	fa = np.asarray(gpu_to_cpu(f),dtype=np.float64)
	if fa.ndim != 1 or fa.shape[0] != nf:
		raiseError('SPOD.reconstruct: f must be a 1D array with %d frequencies!'%nf)
	fpos = fa[fa>0]
	if fpos.size == 0:
		raiseError('SPOD.reconstruct: f must contain at least one positive frequency!')
	idx = np.rint(fa/fpos.min()).astype(np.int64)
	if not np.array_equal(np.sort(idx),np.arange(nf,dtype=np.int64)):
		raiseError('SPOD.reconstruct: f is not a valid frequency axis!')
	# Number of points in each window
	if nDFT == 0:
		nDFT = 2*(nf-1)
	if nDFT % 2 != 0:
		raiseError('SPOD.reconstruct: nDFT (%d) must be even!'%nDFT)
	if nf != nDFT//2 + 1:
		raiseError('SPOD.reconstruct: the number of frequencies (%d) is not consistent with nDFT (%d)!'%(nf,nDFT))
	# Number of overlapping snapshots
	if nolap == 0:
		nolap = nDFT//2
	if nolap < 0 or nolap >= nDFT:
		raiseError('SPOD.reconstruct: nolap (%d) must be within 0 and nDFT-1 (%d)!'%(nolap,nDFT-1))
	# Number of modes
	if nmod <= 0 or nmod > nBlks:
		nmod = nBlks
	# Frequency selection: positions are 1-based, as in extract_modes. The
	# selection is applied by zeroing the columns of A of the frequencies
	# that are not selected, which is equivalent to a band-pass filter of
	# the reconstructed field; the full frequency axis f is still needed to
	# recover the natural frequency bin of each column
	if freqs is not None or fmin is not None or fmax is not None:
		sel = np.ones(nf,dtype=bool)
		if freqs is not None:
			fq = np.asarray(freqs,dtype=np.float64).ravel()
			if fq.size > 0:
				if not np.array_equal(np.rint(fq),fq):
					raiseError('SPOD.reconstruct: freqs must contain integer frequency positions!')
				fqi = fq.astype(np.int64)
				if fqi.min() < 1 or fqi.max() > nf:
					raiseError('SPOD.reconstruct: freqs positions must be within 1 and %d!'%nf)
				fsel = np.zeros(nf,dtype=bool)
				fsel[np.unique(fqi)-1] = True
				sel &= fsel
		if fmin is not None or fmax is not None:
			if fmin is not None and fmax is not None and fmin > fmax:
				raiseError('SPOD.reconstruct: fmin (%g) must not be larger than fmax (%g)!'%(fmin,fmax))
			# Inclusive bounds with a tiny relative tolerance, absorbing the
			# roundoff of the frequency axis (e.g. a stored 10.000000000000002)
			if fmin is not None: sel &= fa >= fmin - 1e-9*np.abs(fmin)
			if fmax is not None: sel &= fa <= fmax + 1e-9*np.abs(fmax)
		if not np.any(sel):
			raiseError('SPOD.reconstruct: the frequency selection does not match any frequency!')
		if not np.all(sel):
			# Zeroing a column of A is exactly equivalent to dropping the
			# frequency from the reconstruction (P*0 = 0); the product
			# creates a new array, so the input A is left untouched
			if cnp is cp: sel = cp.asarray(sel)
			A = A*sel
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
		Qb  = cnp.zeros((M,nf),P.dtype)
		for r in range(nmod):
			Qb += P[M*r:M*(r+1),:]*A[r*nBlks+b,:]
		# Scatter the energy-sorted columns to their natural frequency bins
		Qbn = cnp.zeros((M,nf),P.dtype)
		Qbn[:,idx] = Qb
		# Undo the doubling of the interior bins of the one-sided spectrum
		Qbn[:,1:nf-1] *= 0.5
		# Complete the spectrum by conjugate symmetry (real signal)
		Qf = cnp.concatenate((Qbn,cnp.conj(Qbn[:,nDFT-nf:0:-1])),axis=1)
		# Inverse FFT and window division
		xblk = cnp.real(cnp.fft.ifft(Qf/fact,axis=1))/window[None,:]
		# Weighted overlap-add
		X[:,i0:i0+nDFT]   = alpha[None,:]*xblk + (1-alpha[None,:])*X[:,i0:i0+nDFT]
		wGlob[i0:i0+nDFT] = wprev + window

	return X
