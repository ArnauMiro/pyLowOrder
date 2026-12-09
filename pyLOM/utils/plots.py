#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Plotting utilities.
#
# Last rev: 27/10/2021
from __future__ import print_function, division

import numpy as np
import matplotlib, matplotlib.pyplot as plt

from ..vmmath import vector_norm
from ..utils  import cr_nvtx as cr, gpu_to_cpu, raiseWarning


DEFAULTSTYLE = {
    'font'    : {
		'size'  : 16,
		'weight'    : 'normal'
	},
    'legend'  : {
		'fontsize'  : 12 
	},
    'text'    : {
		'usetex'    : False
	},
    'axes'    : {
		'linewidth' : 2.75 
	},
    'savefig' : {
		'bbox'      : 'tight'
	}
}

def show_plots():
	r'''Show the figures, as matplotlib.pyplot.show.'''
	plt.show()

def close_plots():
	r'''Close the current figure, as matplotlib.pyplot.close.'''
	plt.close()

def style_plots(styleDict=DEFAULTSTYLE):
<<<<<<< HEAD
	'''
	Define a common plot style in the scripts.

	Args:
		styleDict (dict) : Dictionary with the styles.
=======
	r'''
	Set a common matplotlib style.

	Args:
		styleDict (dict, optional): Groups of rc parameters, ``{'group': {'parameter': value}}`` (default: ``DEFAULTSTYLE``).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	for key in styleDict.keys():
		matplotlib.rc(key,**styleDict[key])

def plotFieldStruct2D(ax,nx,ny,ndim,xyz,field,dim,cmap,clear=False):
<<<<<<< HEAD
	'''
	Plot a 2D point or cell centered field on an structured mesh.

	Args:
		ax (matplotlib.axes.Axes) : Matplotlib axes where to plot.
		nx (int) : Number of points to plot in the x direction.
		ny (int) : Number of points to plot in the y direction.
		ndim (int) : Number of dimensions of the ``field``.
		xyz (np.ndarray) : Points array.
		field (np.ndarray) : Field array.
		dim (int) : Dimension of ``field`` to print.
		cmap : Colormap to use in the plot.
		clear (bool, optional) : If ``true``, ``ax`` is cleared before plotting.
			The default is ``False``.

	Returns:
		plt.axes:
			The contourf plot object.
=======
	r'''
	Filled contours of a field on a 2D structured mesh.

	Args:
		ax (matplotlib.axes.Axes): Axes to draw in.
		nx (int): Number of points in x.
		ny (int): Number of points in y.
		ndim (int): Number of components of the field.
		xyz (np.ndarray): Coordinates (nx*ny,ndim).
		field (np.ndarray): Field values, components interleaved point by point (ndim*nx*ny,).
		dim (int): Component to plot, from 0; a negative value plots the magnitude.
		cmap (matplotlib.colors.Colormap): Colormap; coolwarm when None.
		clear (bool, optional): Clear the axes first (default: ``False``).

	Returns:
		matplotlib.contour.QuadContourSet: The contours.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	# Clear the axis if needed
	if clear: ax.clear()
	# Obtain the colormap if needed
	if cmap is None: cmap = plt.get_cmap('coolwarm',256)
	# Obtain X, Y matrices
	X = xyz[:,0].reshape((nx,ny),order='c').T
	Y = xyz[:,1].reshape((nx,ny),order='c').T
	# Obtain data matrix
	Z = field.reshape((nx,ny,ndim),order='c').T if ndim > 1 else field.reshape((nx,ny),order='c').T
	levels = np.linspace(-1e-2, 1e-2, 11)
	# Scalar field, component dim of a vector field, or its magnitude when dim < 0
	if ndim == 1: Zp = Z
	else:         Zp = Z[dim,:,:] if dim >= 0 else np.linalg.norm(Z,axis=0)
	return ax.contourf(X,Y,Zp,cmap=cmap)

def plotResidual(S,fig=None,ax=None):
<<<<<<< HEAD
	'''
	Given the S matrix as a vector, plot the accumulated residual.

	Args:
		S : The vector of residuals.
		fig (optional) : Matplotlib figure to plot the residuals. If None (as
			default) a new one is created.
		ax (optional) : Matplotlib axes to plot the residuals. If None (as
			default) a new one is created.

	Return:
		[plt.figures, plt.axes]:
			Figure and axes whith the plots.
=======
	r'''
	Plot the residual of the truncation against the number of modes kept.

	Args:
		S (np.ndarray): Singular values (K,).
		fig (matplotlib.figure.Figure, optional): Figure to draw in; a new one is created when None (default: ``None``).
		ax (matplotlib.axes.Axes, optional): Axes to draw in; new ones are created when None (default: ``None``).

	Returns:
		tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and axes of the plot.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	S = gpu_to_cpu(S)
	# Build figure and axes
	if fig is None:
		fig = plt.figure(figsize=(8,6),dpi=100)
	if ax is None:
		ax = fig.add_subplot(1,1,1)
	# Compute accumulated residual
	accumulative_S  = np.array([vector_norm(S,ii) for ii in range(S.shape[0])],np.double)
	accumulative_S /= accumulative_S[0]
	# Plot accumulated residual
	ax.semilogy(np.arange(1,S.shape[0]+1),accumulative_S,'bo')
	# Set labels
	ax.set_ylabel(r'$\varepsilon_1$')
	ax.set_xlabel(r'Truncation size')
	ax.set_title(r'Tolerance')
	# Return
	return fig, ax

def plotModalErrorBars(error:np.ndarray):
<<<<<<< HEAD
	'''
	Do a barplot of a 1D array of errors, where each element is the error
	associated in the prediction of a mode.

	Args:
		error (np.ndarray) : Error array.

	Return:
		[plt.figures, plt.axes]:
			Figure and axes whith the plots.
=======
	r'''
	Bar plot of the error of each mode.

	Args:
		error (np.ndarray): Error of each mode (K,).

	Returns:
		tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and axes of the plot.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	indices = np.arange(len(error))+1
	cmap    = plt.cm.jet
	colors  = cmap(np.linspace(0.1, 0.9, len(error)))
	fig, ax = plt.subplots(figsize=(20, 3))
	bars = ax.bar(indices, error, capsize=5, color=colors, edgecolor='black')
	ax.set_xlabel("Rank", fontsize=14)
	ax.set_ylabel("Average Relative Error", fontsize=14)
	ax.set_xticks(indices[24::25])
	ax.set_xticklabels([f"{i}" for i in indices[24::25]], fontsize=12)
	ax.tick_params(axis='both', labelsize=12)
	fig.tight_layout()
	return fig, ax

def plotTimeSeries(time:np.ndarray, truth:np.ndarray, pred:np.ndarray, std:np.ndarray = None):
<<<<<<< HEAD
	'''
	Function to plot the comparison between the truth and predicted N temporal series.

	Args:
		time (np.ndarray) : Time array.
		truth (np.ndarray) : Truth values.
		pred (np.ndarray) : Prediction values.
		std (np.ndarray, optional) : Standard deviation values.

	Return:
		Figure and axes whith the plots.
=======
	r'''
	Compare predicted and true time series, with a 95% band when the standard deviation is given.

	Args:
		time (np.ndarray): Instants (nt,).
		truth (np.ndarray): True series (N,nt).
		pred (np.ndarray): Predicted series (N,nt).
		std (np.ndarray, optional): Standard deviation of the prediction (N,nt) (default: ``None``).

	Returns:
		tuple[matplotlib.figure.Figure, np.ndarray]: Figure and its N axes.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	N, nt = truth.shape
	std   = std if std is not None else np.zeros((N,nt))
	fig, axs = plt.subplots(N,1, figsize=(20, 3*N))
	axs = axs.flatten()
	for rr in range(len(axs)):
		if rr == 0:
			axs[rr].plot(time, pred[rr], 'r-.', label='Prediction')
			axs[rr].plot(time, truth[rr], 'b--', label='Truth')
		else:
			axs[rr].plot(time, pred[rr], 'r-.')
			axs[rr].plot(time, truth[rr], 'b--')
		axs[rr].fill_between(time, pred[rr] - 1.96*std[rr], pred[rr] + 1.96*std[rr], color='r', alpha=0.25) #95% confidence interval of a Gaussian distribution
		axs[rr].set_ylabel('Mode %i' % rr)
	fig.legend()
	fig.tight_layout()
	return fig, axs


try:
	import pyvista as pv

	def _cells_and_offsets(conec):
		'''
		Build the offsets and cells array to create an UnstructuredGrid.

		Args:
			conec : Mesh connectivity.

		Returns:
			Cells and offset arrays.
		'''
		# Compute points per cell
		ppcell = np.sum(conec >= 0,axis=1)
		# Compute cells for pyVista, with the number of points per cell on front
		cells = np.c_[ppcell,conec]
		# Now we get rid of any -1 entries for mixed meshes
		cellsf = cells.flatten('c')
		cellsf = cellsf[cellsf>=0]
		# Now build the offsets vector
		offset = np.zeros((ppcell.shape[0]+1,),np.int32)
		offset[1:] = np.cumsum(ppcell)
		return cellsf, offset

	@cr('plots.pyvista_snap')
	def plotSnapshot(mesh,dset,vars=[],idim=0,instant=0,**kwargs):
<<<<<<< HEAD
		'''
		Plot using pyVista.

		Args:
			mesh (pyLOM.Mesh) : Mesh.
			dset (pyLOM.Dataset) : Dataset.
			vars (list, optional) : List of strings containing the fields to
				plot.
			idim (optional) : Dimension to plot.
			instant (optional) : Instant to plot.
			**kwargs : Arguments forwarded to ``ugrid.plot``.

		Returns:
			The plot object.
=======
		r'''
		Plot fields of one instant on the mesh with pyvista; only warns if pyvista is not available.

		Args:
			mesh (Mesh): Mesh of the data.
			dset (Dataset): Dataset with the fields.
			vars (list, optional): Names of the fields to plot (default: ``[]``).
			idim (int, optional): Axis of the fields, after the points, that the instants index (default: ``0``).
			instant (int, optional): Instant to plot (default: ``0``).
			**kwargs: Passed to pyvista's plot.

		Returns:
			object: The output of pyvista's plot.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		# First create the unstructured grid
		cells, offsets = _cells_and_offsets(mesh.connectivity)
		# Create the unstructured grid
		ugrid = pv.UnstructuredGrid(offsets,cells,mesh.eltype2VTK,mesh.xyz) if pv.vtk_version_info.major < 9 else pv.UnstructuredGrid(cells,mesh.eltype2VTK,mesh.xyz)
        # Load the variables inside the unstructured grid
		for v in vars:
			info   = dset.info(v)
			sliced = tuple([np.s_[:]] + [0 if i != idim else instant for i in range(len(dset[v].shape)-1)])
			if info['point']:
				ugrid.point_data[v] = mesh.reshape_var(dset[v][sliced],info)
			else:
				ugrid.cell_data[v]  = mesh.reshape_var(dset[v][sliced],info)
		# Launch plot
		return ugrid.plot(**kwargs)

	@cr('plots.pyvista_layout')
	def plotLayout(mesh,dset,nrows,ncols,imode,vars=[],cmap='jet',title='',off_screen=False,**kwargs):
<<<<<<< HEAD
		'''
		Plot using pyVista.

		Args:
			mesh (pyLOM.Mesh) : Mesh.
			dset (pyLOM.Dataset) : Dataset.
			nrows (int) : Number of rows of windows to plot.
			ncols (int) : Number of columns of windows to plot.
			impode (int) : Component of the field to plot.
			vars (list, optional) : List of strings containing the fields to
				plot.
			cmap (optional) : Colormap.
			title (str, optional) : Plot title.
			off_screen (bool, optional) : Renders off screen when ``True``.
			**kwargs : Arguments forwarded to ``plotter.plot``.

		Returns:
			The plot object.
=======
		r'''
		Plot one component of several fields in a grid of pyvista subplots; only warns if pyvista is not available.

		Args:
			mesh (Mesh): Mesh of the data.
			dset (Dataset): Dataset with the fields.
			nrows (int): Number of rows of subplots.
			ncols (int): Number of columns of subplots.
			imode (int): Component of the fields to plot.
			vars (list, optional): Names of the fields, one per subplot (default: ``[]``).
			cmap (str, optional): Colormap (default: ``'jet'``).
			title (str, optional): Title of the first subplot (default: ``''``).
			off_screen (bool, optional): Render without opening a window (default: ``False``).
			**kwargs: Passed to pyvista's show, for example ``screenshot``.

		Returns:
			object: The output of pyvista's show.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		# First create the unstructured grid
		cells, offsets = _cells_and_offsets(mesh.connectivity)
		# Create the unstructured grid
		ugrid =  pv.UnstructuredGrid(offsets,cells,mesh.eltype2VTK,mesh.xyz) if pv.vtk_version_info.major < 9 else pv.UnstructuredGrid(cells,mesh.eltype2VTK,mesh.xyz)
		# Load the variables inside the unstructured grid
		plotter = pv.Plotter(shape=(nrows,ncols),off_screen=off_screen)
		irow, icol = 0, 0
		for ivar, v in enumerate(vars):
			# Add variable to mesh
			info = dset.info(v)
			if info['point']:
				ugrid.point_data[v] = mesh.reshape_var(dset[v],info)
			else:
				ugrid.cell_data[v]  = mesh.reshape_var(dset[v],info)
			# Plot
			plotter.subplot(irow,icol)
			if ivar == 0: plotter.add_text(title)
			plotter.add_mesh(ugrid,scalars=v,cmap=cmap,component=imode,copy_mesh=True)
			# Check irow, icol bounds
			icol += 1
			if icol == ncols:
				icol  = 0
				irow += 1
		# Launch plot
		return plotter.show(**kwargs)

except:
	def plotSnapshot(mesh,dset,vars=[],idim=0,instant=0,**kwargs):
<<<<<<< HEAD
		'''
		Plot using pyVista.

		Args:
			mesh (pyLOM.Mesh) : Mesh.
			dset (pyLOM.Dataset) : Dataset.
			vars (list, optional) : List of strings containing the fields to
				plot.
			idim (optional) : Dimension to plot.
			instant (optional) : Instant to plot.
			**kwargs : Arguments forwarded to ``ugrid.plot``.

		Returns:
			The plot object.
=======
		r'''
		Plot fields of one instant on the mesh with pyvista; only warns if pyvista is not available.

		Args:
			mesh (Mesh): Mesh of the data.
			dset (Dataset): Dataset with the fields.
			vars (list, optional): Names of the fields to plot (default: ``[]``).
			idim (int, optional): Axis of the fields, after the points, that the instants index (default: ``0``).
			instant (int, optional): Instant to plot (default: ``0``).
			**kwargs: Passed to pyvista's plot.

		Returns:
			object: The output of pyvista's plot.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		raiseWarning('Import - Problems loading pyVista!',False)

	def plotLayout(mesh,dset,nrows,ncols,imode,vars=[],cmap='jet',title='',off_screen=False,**kwargs):
<<<<<<< HEAD
		'''
		Plot using pyVista.

		Args:
			mesh (pyLOM.Mesh) : Mesh.
			dset (pyLOM.Dataset) : Dataset.
			nrows (int) : Number of rows of windows to plot.
			ncols (int) : Number of columns of windows to plot.
			impode (int) : Component of the field to plot.
			vars (list, optional) : List of strings containing the fields to
				plot.
			cmap (optional) : Colormap.
			title (str, optional) : Plot title.
			off_screen (bool, optional) : Renders off screen when ``True``.
			**kwargs : Arguments forwarded to ``plotter.plot``.

		Returns:
			The plot object.
=======
		r'''
		Plot one component of several fields in a grid of pyvista subplots; only warns if pyvista is not available.

		Args:
			mesh (Mesh): Mesh of the data.
			dset (Dataset): Dataset with the fields.
			nrows (int): Number of rows of subplots.
			ncols (int): Number of columns of subplots.
			imode (int): Component of the fields to plot.
			vars (list, optional): Names of the fields, one per subplot (default: ``[]``).
			cmap (str, optional): Colormap (default: ``'jet'``).
			title (str, optional): Title of the first subplot (default: ``''``).
			off_screen (bool, optional): Render without opening a window (default: ``False``).
			**kwargs: Passed to pyvista's show, for example ``screenshot``.

		Returns:
			object: The output of pyvista's show.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		raiseWarning('Import - Problems loading pyVista!',False)

