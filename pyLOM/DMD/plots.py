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
from ..utils       import gpu_to_cpu
from ..utils.plots import plotResidual, plotFieldStruct2D, plotSnapshot, plotLayout


def plotMode(Phi, omega, mesh, dset, ivar, pointData=True, modes=np.array([1],np.int32),**kwargs):
	r'''
	Plot the real and imaginary parts of some DMD modes on the mesh with pyvista.

	Args:
		Phi (np.ndarray): Modes (nvars*npoints,K).
		omega (np.ndarray): Angular frequency of the modes (K,), used in the title as St = abs(omega)/(2 pi).
		mesh (Mesh): Mesh of the data.
		dset (pyLOM.Dataset): Dataset of the case; two temporary fields are added and removed.
		ivar (int): Position of the variable among the stacked ones, from 1.
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		modes (np.ndarray, optional): Modes to plot, from 1 (default: ``[1]``).
		**kwargs: Passed to the pyvista plotter; ``screenshot`` may contain a %d for the mode, ``off_screen`` renders without a window.
	'''
	Phi, omega = gpu_to_cpu(Phi), gpu_to_cpu(omega)
	# Extract the modes to be plotted
	npoints = mesh.size(pointData)
	Phi_real = extract_modes(Phi,ivar,npoints,real=True,modes=modes)
	Phi_imag = extract_modes(Phi,ivar,npoints,real=False,modes=modes)
	# Add to the dataset
	dset.add_field('PHI_REAL',len(modes),Phi_real)
	dset.add_field('PHI_IMAG',len(modes),Phi_imag)	
	# Loop over the modes
	screenshot = kwargs.pop('screenshot',None)
	off_screen = kwargs.pop('off_screen',False)
	for imode, mode in enumerate(modes):
		if screenshot is not None: kwargs['screenshot'] = screenshot % imode
		plotLayout(mesh,dset,2,1,imode,vars=['PHI_REAL','PHI_IMAG'],title='Mode %d St = %.3f' % (mode-1, np.abs(omega[mode-1])/(2*np.pi)),off_screen=off_screen,**kwargs)
	# Remove from dataset
	dset.delete('PHI_REAL')
	dset.delete('PHI_IMAG')


def ritzSpectrum(real, imag, fig = None, ax = None, cmap = None):
	r'''
	Plot the eigenvalues (Ritz spectrum) with the unit circle.

	Args:
		real (np.ndarray): Real part of the eigenvalues (K,).
		imag (np.ndarray): Imaginary part of the eigenvalues (K,).
		fig (matplotlib.figure.Figure, optional): Figure to draw in; a new one is created when None (default: ``None``).
		ax (matplotlib.axes.Axes, optional): Axes to draw in; new ones are created when None (default: ``None``).
		cmap (str, optional): Color of the markers (default: ``'r'``).

	Returns:
		tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and axes of the plot.
	'''
	real, imag = gpu_to_cpu(real), gpu_to_cpu(imag)
	if fig is None:
		fig = plt.figure(figsize=(8,6),dpi=100)
	if ax is None:
		ax = fig.add_subplot(1,1,1)
	if cmap is None:
		cmap = 'r'
	theta = np.array(range(101))*2*np.pi/100
	ax.plot(np.cos(theta), np.sin(theta), c = 'k')
	ax.scatter(real, imag, c = cmap)
	ax.axis('equal')
	ax.set(xlabel = r'$\mu_{Re}$', ylabel = r'$\mu_{Imag}$', title = 'Ritz spectrum')
	return fig, ax

def amplitudeFrequency(omega, amplitude, fig = None, ax = None, cmap = None, mark = None, norm = False):
	r'''
	Plot the amplitude of the modes against their frequency, St = omega/(2 pi).

	Args:
		omega (np.ndarray): Angular frequency of the modes (K,).
		amplitude (np.ndarray): Amplitudes of the modes (K,).
		fig (matplotlib.figure.Figure, optional): Figure to draw in; a new one is created when None (default: ``None``).
		ax (matplotlib.axes.Axes, optional): Axes to draw in; new ones are created when None (default: ``None``).
		cmap (str, optional): Color of the markers (default: ``'r'``).
		mark (str, optional): Marker style (default: ``'X'``).
		norm (bool, optional): Divide the amplitudes by the largest one (default: ``False``).

	Returns:
		tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and axes of the plot.
	'''
	omega, amplitude = gpu_to_cpu(omega), gpu_to_cpu(amplitude)
	if fig is None:
		fig = plt.figure(figsize=(8,6),dpi=100)
	if ax is None:
		ax = fig.add_subplot(1,1,1)
	if cmap is None:
		cmap = 'r'
	if mark is None:
		mark = 'X'
	if norm is True:
		amplitude = np.abs(amplitude)/np.max(np.abs(amplitude))
	else:
		amplitude = np.abs(amplitude)
	ax.scatter(omega/(2*np.pi), amplitude, c = cmap, marker = mark)
	ax.set(xlabel = 'St', ylabel = 'Amplitude', title = 'Amplitude vs Frequency of the DMD Modes')
	ax.set_yscale('log')
	return fig, ax

def dampingFrequency(omega, delta, fig = None, ax = None, cmap = None, mark = None):
	r'''
	Plot the absolute growth rate of the modes against their frequency, St = omega/(2 pi).

	Args:
		omega (np.ndarray): Angular frequency of the modes (K,).
		delta (np.ndarray): Growth rate of the modes (K,).
		fig (matplotlib.figure.Figure, optional): Figure to draw in; a new one is created when None (default: ``None``).
		ax (matplotlib.axes.Axes, optional): Axes to draw in; new ones are created when None (default: ``None``).
		cmap (str, optional): Color of the markers (default: ``'r'``).
		mark (str, optional): Marker style (default: ``'X'``).

	Returns:
		tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and axes of the plot.
	'''
	omega, delta = gpu_to_cpu(omega), gpu_to_cpu(delta)
	if fig is None:
		fig = plt.figure(figsize=(8,6),dpi=100)
	if ax is None:
		ax = fig.add_subplot(1,1,1)
	if cmap is None:
		cmap = 'r'
	if mark is None:
		mark = 'X'
	ax.scatter(omega/(2*np.pi), np.abs(delta), c = cmap, marker = mark)
	ax.set(xlabel = 'St', ylabel = 'Damping Ratio', title = 'Damping ratio vs Frequency of the DMD Modes')
	ax.set_yscale('log')
	return fig, ax


def eigenvalueUncertainty(stats, conf=0.95, trials=True, fig=None, ax=None, cmap=None):
	r'''
	Continuous time eigenvalues of BOP-DMD with the spread of the trials.

	For every mode, plots the mean eigenvalue, the eigenvalues of the trials
	(when trials is True) and the confidence ellipse of a normal distribution
	with the mean and covariance of the real and imaginary parts over the
	trials, as in Askham and Kutz (2018), figure 3. The x axis is the growth
	rate Re(alpha) and the y axis the angular frequency Im(alpha).

	Args:
		stats (dict): Statistics returned by runBOP (needs ``alpha`` and ``alpha_trials``).
		conf (float, optional): Probability inside the ellipses, between 0 and 1 (default: ``0.95``).
		trials (bool, optional): Also plot the eigenvalue of every trial (default: ``True``).
		fig (matplotlib.figure.Figure, optional): Figure to draw in; a new one is created when None (default: ``None``).
		ax (matplotlib.axes.Axes, optional): Axes to draw in; new ones are created when None (default: ``None``).
		cmap (str, optional): Colormap of the modes (default: ``'tab10'``).

	Returns:
		tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and axes of the plot.
	'''
	alpha   = np.asarray(stats['alpha'])
	samples = np.asarray(stats['alpha_trials'])
	if fig is None:
		fig = plt.figure(figsize=(8,6),dpi=100)
	if ax is None:
		ax = fig.add_subplot(1,1,1)
	colors = plt.get_cmap('tab10' if cmap is None else cmap)
	# Radius of the ellipse for a 2D normal distribution: the chi-squared quantile with 2 degrees of freedom
	radius = np.sqrt(-2.*np.log(1.-conf))
	theta  = np.linspace(0,2*np.pi,101)
	circle = np.vstack([np.cos(theta),np.sin(theta)])
	for imode in range(alpha.shape[0]):
		c = colors(imode % colors.N)
		s = np.vstack([samples[:,imode].real,samples[:,imode].imag])
		if trials: ax.scatter(s[0],s[1],s=4,color=c,alpha=0.4)
		cov  = np.cov(s)
		w, v = np.linalg.eigh(cov)
		ell  = s.mean(axis=1)[:,None] + radius*v.dot(np.sqrt(np.maximum(w,0.))[:,None]*circle)
		ax.plot(ell[0],ell[1],color=c,lw=1)
		ax.scatter(alpha[imode].real,alpha[imode].imag,color=c,marker='x',s=40,label='mode %d'%(imode+1))
	ax.axvline(0.,color='k',lw=0.5)
	ax.set(xlabel=r'$\mathrm{Re}(\alpha)$', ylabel=r'$\mathrm{Im}(\alpha)$', title='BOP-DMD eigenvalues, %d%% confidence ellipses'%round(100*conf))
	return fig, ax

def eigenvalueHistogram(stats, mode=1, bins=20, fig=None, axes=None):
	r'''
	Histograms of the real and imaginary parts of one BOP-DMD eigenvalue over the trials.

	Each histogram is drawn as a density with the normal distribution of the
	same mean and standard deviation, as in Sashidhar and Kutz (2022), figure 6.

	Args:
		stats (dict): Statistics returned by runBOP (needs ``alpha_trials``).
		mode (int, optional): Mode to plot, from 1 (default: ``1``).
		bins (int, optional): Number of bins of the histograms (default: ``20``).
		fig (matplotlib.figure.Figure, optional): Figure to draw in; a new one is created when None (default: ``None``).
		axes (list, optional): Two axes for the real and imaginary parts; new ones are created when None (default: ``None``).

	Returns:
		tuple[matplotlib.figure.Figure, list]: Figure and axes of the plot.
	'''
	a = np.asarray(stats['alpha_trials'])[:,mode-1]
	if fig is None:
		fig = plt.figure(figsize=(10,4),dpi=100)
	if axes is None:
		axes = [fig.add_subplot(1,2,1), fig.add_subplot(1,2,2)]
	for ax, x, name in zip(axes,(a.real,a.imag),(r'$\mathrm{Re}(\alpha)$',r'$\mathrm{Im}(\alpha)$')):
		mu, sd = x.mean(), x.std()
		ax.hist(x,bins=bins,density=True,color='0.7')
		if sd > 0:
			xx = np.linspace(x.min(),x.max(),200)
			ax.plot(xx,np.exp(-0.5*((xx-mu)/sd)**2)/(sd*np.sqrt(2*np.pi)),'k')
		ax.set(xlabel=name, ylabel='density', title='mode %d: mean %.4g, std %.2g'%(mode,mu,sd))
	fig.tight_layout()
	return fig, axes

def plotModeStd(Phi_std, omega, mesh, dset, ivar, pointData=True, modes=np.array([1],np.int32),**kwargs):
	r'''
	Plot the standard deviation of some BOP-DMD modes on the mesh with pyvista.

	Args:
		Phi_std (np.ndarray): Standard deviation of the modes (nvars*npoints,K), stats['Phi_std'] of runBOP.
		omega (np.ndarray): Angular frequency of the modes (K,), used in the title as St = abs(omega)/(2 pi).
		mesh (Mesh): Mesh of the data.
		dset (pyLOM.Dataset): Dataset of the case; a temporary field is added and removed.
		ivar (int): Position of the variable among the stacked ones, from 1.
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		modes (np.ndarray, optional): Modes to plot, from 1 (default: ``[1]``).
		**kwargs: Passed to the pyvista plotter; ``screenshot`` may contain a %d for the mode, ``off_screen`` renders without a window.
	'''
	Phi_std, omega = gpu_to_cpu(Phi_std), gpu_to_cpu(omega)
	npoints = mesh.size(pointData)
	dset.add_field('PHI_STD',len(modes),extract_modes(Phi_std,ivar,npoints,real=True,modes=modes))
	screenshot = kwargs.pop('screenshot',None)
	off_screen = kwargs.pop('off_screen',False)
	for imode, mode in enumerate(modes):
		if screenshot is not None: kwargs['screenshot'] = screenshot % imode
		plotLayout(mesh,dset,1,1,imode,vars=['PHI_STD'],title='Standard deviation of mode %d St = %.3f' % (mode-1, np.abs(omega[mode-1])/(2*np.pi)),off_screen=off_screen,**kwargs)
	dset.delete('PHI_STD')
