#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# DMD plotting utilities.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np
import matplotlib.pyplot as plt

from .utils        import extract_modes
from ..utils       import gpu_to_cpu, MPI_RANK, mpi_reduce, raiseError, raiseWarning
from ..utils.plots import plotLayout
from ..utils.gpu   import cp
from ..            import Mesh, Dataset


def plotMode(L:np.ndarray, P:np.ndarray, freqs:np.ndarray, mesh:Mesh, dset:Dataset, ivar:int, pointData:bool=True, modes:np.ndarray=np.array([1],np.int32),**kwargs):
	r'''
	Plot some SPOD modes on the mesh with pyvista.

	Complex modes are plotted as their real and imaginary parts side by side,
	real modes as a single field.

	Args:
		L (np.ndarray): Modal energy (nf,nBlks).
		P (np.ndarray): Modes (nvars*npoints*nBlks,nf).
		freqs (np.ndarray): Frequencies of the modes (nf,).
		mesh (Mesh): Mesh of the data.
		dset (pyLOM.Dataset): Dataset of the case; a temporary field is added and removed.
		ivar (int): Position of the variable among the stacked ones, from 1.
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		modes (np.ndarray, optional): Modes (frequencies) to plot, from 1 (default: ``[1]``).
		**kwargs: Passed to the pyvista plotter; ``screenshot`` may contain a %d for the mode, ``off_screen`` renders without a window.
	'''
	L, P = gpu_to_cpu(L), gpu_to_cpu(P)
	# Extract the modes to be plotted. The fields must be real (the
	# visualization backends work with real scalars), so a complex mode
	# is shown as the pair of real fields (real, imaginary part)
	npoints = mesh.size(pointData)
	if np.iscomplexobj(P):
		dset.add_field('P_MODES_REAL',len(modes),extract_modes(L,P,ivar,npoints,modes=modes,kind='real'))
		dset.add_field('P_MODES_IMAG',len(modes),extract_modes(L,P,ivar,npoints,modes=modes,kind='imag'))
		vars, ncols, title = ['P_MODES_REAL','P_MODES_IMAG'], 2, 'Mode %d St = %.3f (real / imag)'
	else:
		dset.add_field('P_MODES',len(modes),extract_modes(L,P,ivar,npoints,modes=modes))
		vars, ncols, title = ['P_MODES'], 1, 'Mode %d St = %.3f'
	# Loop over the modes
	screenshot = kwargs.pop('screenshot',None)
	off_screen = kwargs.pop('off_screen',False)
	for imode, mode in enumerate(modes):
		if screenshot is not None: kwargs['screenshot'] = screenshot % imode
		plotLayout(mesh,dset,1,ncols,imode,vars=vars,title=title % (mode-1, np.abs(freqs[mode-1])),off_screen=off_screen,**kwargs)
	# Remove from dataset
	for v in vars: dset.delete(v)

def plotSpectra(f:np.ndarray, L:np.ndarray, fig:plt.figure=None, ax:plt.axes=None):
	r'''
	Plot the modal energy against the frequency, one line per block, in log scale.

	The f = 0 bin is not plotted: it is not representable on the
	logarithmic axis, and with remove_mean=True it carries no
	physical content.

	In addition to the per-block spectra (colored lines with
	markers), a thick black dashed line without markers shows the
	sum of all the blocks at each frequency.

	Args:
		f (np.ndarray): Frequencies (nf,).
		L (np.ndarray): Modal energy (nf,nBlks).
		fig (matplotlib.figure.Figure, optional): Figure to draw in; a new one is created when None (default: ``None``).
		ax (matplotlib.axes.Axes, optional): Axes to draw in; new ones are created when None (default: ``None``).

	Returns:
		tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and axes of the plot.
	'''
	L, f = gpu_to_cpu(L), gpu_to_cpu(f)
	# Get or recover axis and figure
	if fig is None:
		fig = plt.figure(figsize=(8,6),dpi=100)
	if ax is None:
		ax = fig.add_subplot(1,1,1)
	# Sort by frequency and drop the f = 0 bin (not representable on a log axis)
	order = np.argsort(f)
	mask  = f[order] > 0
	f_s   = f[order][mask]
	L_s   = L[order][mask]
	# Plot the per-block spectra and their sum
	for ii in range(L_s.shape[1]):
		ax.loglog(f_s, L_s[:,ii], 'o-')
	ax.loglog(f_s, L_s.sum(axis=1),'--',color='black',linewidth=2,label='sum of blocks')
	ax.legend()
	ax.set_xlabel('St')
	ax.set_ylabel(r'$\lambda_i$')
	return fig, ax


def plotConvergence(PRef:np.ndarray, fRef:np.ndarray, PRed:list, fRed:list, W=None, labels:list=None, fig:plt.figure=None, ax:plt.axes=None):
	r'''
	Plot the convergence of the SPOD modes of a block with respect to the reference ones.
	The modes of the same block must have been extracted with extract_modes with
	reshape=False, and with kind='complex' for complex modes so that the phase information
	is kept. The y axis runs from 0 to 1 with a small headroom above 1 so that the fully
	converged modes are visible, and a dashed reference line is drawn at mu = 0.95.

	As every SPOD run sorts the columns of P by decreasing energy independently, the
	column j of the modes need not be at the same frequency in every run. The columns
	are realigned here by matching the frequencies of each run, given by fRef and fRed,
	against those of the reference: only the frequencies present in every run are kept,
	with a warning for the dropped ones, and they are plotted in increasing order.

	For each reduced run, mu is the modulus of the W-weighted inner product of the
	reference and the reduced modes normalized by their norms: the absolute value of
	the cosine of their angle for real modes, and the phase-matched cosine for complex
	modes, which is insensitive to the arbitrary phase that each SPOD run assigns to
	its modes.

	.. note::
		As the spatial modes are distributed over the processors, the per-mode sums are
		computed on the local slice and reduced over the whole domain before the plot is
		drawn. The reduction is collective, so every rank must call this function; only
		the root rank produces the figure.

	Args:
		PRef (np.ndarray): Reference modes (npoints,nmodes), as returned by extract_modes with reshape=False.
		fRef (np.ndarray): Frequencies of the columns of PRef (nmodes,).
		PRed (list): Modes of the reduced runs, each (npoints,nmodes) as PRef.
		fRed (list): Frequencies of the columns of the modes of each reduced run, one array per run in the order of PRed. They must always be passed: as the columns of the modes of every run, and with them their frequencies, are sorted by decreasing energy independently, two runs sharing the same frequency set need not have it in the same order.
		W (np.ndarray, optional): Diagonal of the inner product weight matrix (npoints,); no weighting when None (default: ``None``).
		labels (list, optional): Legend label of each reduced run; ``'Run k'`` when None (default: ``None``).
		fig (matplotlib.figure.Figure, optional): Figure to draw in; a new one is created when None (default: ``None``).
		ax (matplotlib.axes.Axes, optional): Axes to draw in; new ones are created when None (default: ``None``).

	Returns:
		tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and axes of the plot on the root rank, the given ones (None by default) on the others.
	'''
	p = cp if type(PRef) is cp.ndarray else np
	w = 1. if W is None else W[:,None]
	# Realign the columns of the modes by frequency before computing the
	# sums below. Every run sorts the columns of P by decreasing energy
	# independently, so column j may be at a different frequency in each
	# run: locate every frequency of the reference in each run, keep the
	# frequencies present in all of them and order them increasingly. This
	# is done identically on every rank, as the frequencies are replicated,
	# so the column selection below picks the same columns everywhere.
	nred = len(PRed)
	if len(fRed) != nred:
		raiseError('plotConvergence needs one array of frequencies per reduced run, got %d for %d runs' % (len(fRed),nred))
	fRef = np.atleast_1d(np.asarray(gpu_to_cpu(fRef)))
	if fRef.shape[0] != PRef.shape[1]:
		raiseError('plotConvergence: %d frequencies given for the %d columns of the reference modes' % (fRef.shape[0],PRef.shape[1]))
	# Position of every frequency of the reference in each reduced run,
	# -1 when the run does not contain it
	matched = []
	for k,(Pk,fk) in enumerate(zip(PRed,fRed)):
		fk = np.atleast_1d(np.asarray(gpu_to_cpu(fk)))
		if fk.shape[0] != Pk.shape[1]:
			raiseError('plotConvergence: %d frequencies given for the %d columns of run %d' % (fk.shape[0],Pk.shape[1],k+1))
		j = np.full(fRef.shape[0],-1,np.int64)
		for i,fi in enumerate(fRef):
			hit = np.flatnonzero(np.isclose(fk,fi))
			if hit.size: j[i] = hit[0]
		matched.append(j)
	# Keep the frequencies present in every run, in increasing order
	kept = np.all([j >= 0 for j in matched],axis=0)
	if not kept.any():
		raiseError('plotConvergence: no frequency of the reference is present in all the runs')
	dropped = fRef[~kept]
	if dropped.size:
		raiseWarning('plotConvergence: dropping %d frequency(ies) not present in all the runs: %s' % (dropped.size,', '.join('%.6g' % v for v in dropped)))
	order = np.argsort(fRef[kept])
	cols  = np.flatnonzero(kept)[order]
	x, PRef = fRef[cols], PRef[:,cols]
	PRed = [Pk[:,j[kept][order]] for Pk,j in zip(PRed,matched)]
	# Each rank only holds the local slice of the modes, so the per-mode
	# sums (columns) are computed locally and reduced over the whole domain
	# below: the inner products sum(w*Ref*conj(Red)) and the squared norms
	# (conj is a no-op for real modes)
	G = [p.sum(w*PRef*p.conj(Pk),axis=0) for Pk in PRed]
	R = [p.sum(w*p.abs(Pk)**2,axis=0) for Pk in [PRef]+list(PRed)]
	# Reduce the local partial sums over the whole domain. This is a
	# collective call: every rank must reach this point. It is a no-op
	# when running serially.
	sums = mpi_reduce(gpu_to_cpu(p.stack(G+R)), op='sum', all=True)
	G, Rf, R = sums[:nred], sums[nred].real, sums[nred+1:].real
	mu = np.abs(G)/np.sqrt(Rf[None,:]*R)

	# Only the root rank draws the figure
	if MPI_RANK != 0:
		return fig, ax

	# Get or recover axis and figure
	if fig is None:
		fig = plt.figure(figsize=(8,6),dpi=100)
	if ax is None:
		ax = fig.add_subplot(1,1,1)
	if labels is None:
		labels = ['Run %d' % (k+1) for k in range(nred)]

	ax.axhline(0.95, color='k', linestyle='--', label=r'$\mu = 0.95$')
	# A little headroom above 1 so that the mu = 1 markers are not
	# clipped by the top border of the axis
	ax.set_ylim(0, 1.05)
	for k in range(nred):
		ax.plot(x, mu[k], 'o-', label=labels[k])
	ax.set_xlabel('St')
	ax.set_ylabel(r'$\mu$')
	ax.legend()
	return fig, ax
