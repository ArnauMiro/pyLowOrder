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
<<<<<<< HEAD
	'''
	Plot the real and imaginary parts of a mode.

	Args:
		- Phi (np.ndarray) : DMD modes.
		- omega (np.ndarray) : Frequency of the modes.
		- mesh (pyLOM.Mesh) : Mesh.
		- dset (pyLOM.Dataset) : Dataset.
		- ivar (int) : Dimension of the modes to plot.
		- pointData (bool, optional) : ``True`` (default) if the fields
			represent data of the node meshes, ``False`` if represent data of
			the cell meshes.
		- modes : Array of modes to plot.
=======
	r'''
	Plot the real and imaginary parts of some DMD modes on the mesh with pyvista.

	Args:
		Phi (np.ndarray): Modes (nvars*npoints,K).
		omega (np.ndarray): Angular frequency of the modes (K,), used in the title as St = abs(omega)/(2 pi).
		mesh (Mesh): Mesh of the data.
		dset (Dataset): Dataset of the case; two temporary fields are added and removed.
		ivar (int): Position of the variable among the stacked ones, from 1.
		pointData (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
		modes (np.ndarray, optional): Modes to plot, from 1 (default: ``[1]``).
		**kwargs: Passed to the pyvista plotter; ``screenshot`` may contain a %d for the mode, ``off_screen`` renders without a window.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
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
<<<<<<< HEAD
	'''
	Given the real and imaginary part of the eigenvalues, plot the Ritz Spectrum
	together with the unit circle.

	Args:
		real (np.ndarray) : Real part of the eigenvalues.
		imag (np.ndarray) : Imaginary part of the eigenvalues.
		fig (plt.figure, optional): Figure object in which the plot will be
			done (default: ``[]``).
		axs (plt.axes, optional): Axes object in which the plot will be done
			(default: ``[]``).
		cmap (optional) : Colormap. Default is ``'r'``.
		
	Returns:
		[plt.figure, plt.axes]: figure and axes objects of the plot
=======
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
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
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

<<<<<<< HEAD
def amplitudeFrequency(omega, amplitude, fig = None, ax = None, cmap = None,
	mark = None, norm = False):
	'''
	Given the frequency and the amplitude of the DMD modes, plot the amplitude
	against the Strouhal number.
		
	Args:
		omega (np.ndarray) : Frequency of the modes.
		amplitude (np.ndarray) : Amplitude of the modes.
		fig (plt.figure, optional): Figure object in which the plot will be
			done (default: ``[]``).
		axs (plt.axes, optional): Axes object in which the plot will be done
			(default: ``[]``).
		cmap (optional) : Colormap. Default is ``'r'``.
		mark (str, optional) : Marks of the plots. Default is ``'X'``.
		norm (bool, optional) : If ``True`` normalise the amplitudes.
		
	Returns:
		[plt.figure, plt.axes]: figure and axes objects of the plot
=======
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
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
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
<<<<<<< HEAD
	'''
	Given the frequency and the damping ratio of the DMD modes,
	plot the amplitude against the Strouhal number.
		
	Args:
		omega (np.ndarray) : Frequency of the modes.
		delta (np.ndarray) : Damping ratio of the modes.
		fig (plt.figure, optional): Figure object in which the plot will be
			done (default: ``[]``).
		axs (plt.axes, optional): Axes object in which the plot will be done
			(default: ``[]``).
		cmap (optional) : Colormap. Default is ``'r'``
		mark (str, optional) : Marks of the plots. Default is ``'X'``.
		
	Returns:
		[plt.figure, plt.axes]: figure and axes objects of the plot
=======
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
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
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
