#!/usr/bin/env python
#
# pyLOM, dataset.
#
# Dataset class, reader and reduction routines.
#
# Last rev: 30/07/2021
from __future__ import print_function, division

import os, numpy as np

from .partition_table import PartitionTable
from .                import inp_out as io
from .utils.mpi       import MPI_RANK, MPI_SIZE, mpi_gather
from .utils           import cr_nvtx as cr, raiseError, raiseWarning, gpu_to_cpu, cpu_to_gpu, pprint
from .vmmath          import data_splitting, find_random_sensors


class Dataset(object):
	'''
	The Dataset class wraps the position of the nodes and the time instants
	with the number of variables and relates them so that the operations 
	in parallel are easier.

	Attributes:
		_xyz (np.ndarray) :    coordinates of the points.
		_vardict (dict) : dictionary containing the variable name and their value.
		_fieldict (dict) : dictionary containing the field name and their value.
		_ptable (PartitionTable) : partition table used.
		_order (np.ndarray) :  ordering of the points.
		_point (bool) :  ``True`` if point data, ``False`` if cell data.
	'''
	def __init__(self, xyz=None, ptable=None, vars=None, order=None, point=True, **kwargs):
<<<<<<< HEAD
		'''
		Class constructor
		
		Arguments:
			xyz (np.ndarray, optional) : coordinates of the points.
			ptable (PartitionTable, optional) : partition table used.
			vars (dict, optional) : dictionary containing the variable name and their value. 
			order (np.ndarray) :  ordering of the points (automatically created if none).
			point (bool, optional) :  ``True`` (as default) if point data, ``False`` if cell data.
			kwargs:  dictionary containing the field name and their value.
=======
		r'''
		Build a dataset from its points, variables and fields.

		Args:
			xyz (np.ndarray, optional): Local point (or cell center) coordinates (npoints,ndim) (default: ``None``).
			ptable (PartitionTable, optional): Partition table of the data (default: ``None``).
			vars (dict, optional): Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``; idim is the axis of the fields, after the points, that the variable spans (default: ``None``, no variables).
			order (np.ndarray, optional): Global index of each local point; 0 to npoints-1 when None (default: ``None``).
			point (bool, optional): Whether the data is on points (True) or cells (False) (default: ``True``).
			**kwargs: Fields, ``name={'ndim': int, 'value': np.ndarray}``, with ndim components per point interleaved in the rows: the rows of point p are ndim*p, ..., ndim*p + ndim - 1.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		self._xyz      = xyz
		self._vardict  = {} if vars is None else vars # a {} default would be shared by every Dataset
		self._fieldict = kwargs
		self._ptable   = ptable
		self._order    = np.arange(xyz.shape[0]) if order is None else order
		self._point    = point

	def __len__(self):
		'''
		Returns:
			int : Number of points.
		'''
		return self._xyz.shape[0]

	def __str__(self):
		'''
		String representation.

		Returns:
			str : Summary of the dataset state.
		'''
		s  = 'Dataset of %d variables:\n' % len(self.varnames)
		for key in self.varnames:
			var    = self.vars[key]['value']
			nanstr = ' (has NaNs) ' if np.any(np.isnan(var)) else ' '
			s     += '  > ' + key + nanstr + ' - max = ' + str(np.nanmax(var)) + ', min = ' + str(np.nanmin(var)) + '\n'
		s += 'and %d fields with %d points:\n' % (len(self.fieldnames),len(self))
		for key in self.fieldnames:
			field  = self.fields[key]['value']
			nanstr = ' (has NaNs) ' if np.any(np.isnan(field)) else ' '
			fstr   = nanstr + '- max = ' + str(np.nanmax(field)) \
										 + ', min = ' + str(np.nanmin(field)) \
										 + ', avg = ' + str(np.nanmean(field)) \
					if len(field) > 0 else '- empty!'
			s     += '  > ' +  key + fstr + '\n'
		return s
		
	# Set and get functions
	def __getitem__(self,key):
		'''
		Dataset[key]

		Recover the value of a field given its key

		Args:
			key (str) : key of the field

		Returns:
			(np.ndarray) : value of the field
		'''
		return self._fieldict[key]['value']

	def __setitem__(self,key,value):
		'''
		Dataset[key] = value

		Set the field of a variable given its key

		Args:
			key (str) : key of the field
			value (np.ndarray) : value to be set the key
		'''
		self._fieldict[key]['value'] = value

	# Functions
	def rename(self,new,old):
<<<<<<< HEAD
		'''
		Rename a variable inside a field.

		Args:
			new (str) : new key of the field.
			old (str) : old key of the field.

		Returns:
			Dataset: self.
=======
		r'''
		Rename a field.

		Args:
			new (str): New name.
			old (str): Current name.

		Returns:
			Dataset: The dataset itself.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		self.fields[new] = self.fields.pop(old)
		return self

	def delete(self,varname):
<<<<<<< HEAD
		'''
		Delete a variable inside a field.

		Args:
			varname (str) : key of the field to remove.

		Returns:
			(np.ndarray) : value of the removed variable.
=======
		r'''
		Remove a field.

		Args:
			varname (str): Name of the field.

		Returns:
			dict: The removed field, ``{'ndim': int, 'value': np.ndarray}``.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		return self.fields.pop(varname)

	def get_variable(self,key:str):
		r'''
		Values of a variable.

		Args:
			key (str): Name of the variable.

		Returns:
			np.ndarray: Values of the variable.
		'''
		return self._vardict[key]['value']

	def set_variable(self,key,value):
<<<<<<< HEAD
		'''
		Set the value of a variable given its key

		Args:
			key (str): name of the variable
			value (np.ndarray) : value of the variable
=======
		r'''
		Replace the values of a variable.

		Args:
			key (str): Name of the variable.
			value (np.ndarray): New values.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		self._vardict[key]['value'] = value

	def get_dim(self,var,idim):
<<<<<<< HEAD
		'''
		Recover the value of a variable for a given dimension
		Aborts if ``idim`` is invalid.

		Args:
			var (str) : name of the variable
			idim (int) : requested dimension

		Returns:
			np.ndarray: requested dimension of the variable
=======
		r'''
		One component of a field with several components.

		Args:
			var (str): Name of the field.
			idim (int): Component, from 0 to ndim-1.

		Returns:
			np.ndarray: Rows of the component (npoints,...).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		ndim = self._fieldict[var]['ndim']
		if idim >= ndim: raiseError(f'Requested dimension {idim} for {var} greater than its number of dimensions {ndim}!')
		return  np.ascontiguousarray(self._fieldict[var]['value'][idim:ndim*len(self):ndim])

	def info(self,var):
<<<<<<< HEAD
		'''
		Returns the information for a certain variable

		Args:
			var (str) : name of the variable

		Returns:
			dict: contains point and ndim data.
=======
		r'''
		Location and number of components of a field.

		Args:
			var (str): Name of the field.

		Returns:
			dict: ``'point'``, whether the data is on points, and ``'ndim'``, the number of components.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		return {'point':self._point,'ndim':self._fieldict[var]['ndim']}
	
	def to_gpu(self,fields=None):
<<<<<<< HEAD
		'''
		Send field data to the GPU

		Args:
			fields (list[str], optional) : list with names of the variables

		Returns:
			Dataset : self
=======
		r'''
		Move fields to the GPU.

		Args:
			fields (list, optional): Names of the fields to move; all of them when None (default: ``None``).

		Returns:
			Dataset: The dataset itself.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		fields = fields if not fields is None else self.fieldnames
		for key in fields:
			self._fieldict[key]['value'] = cpu_to_gpu(self._fieldict[key]['value'])
		return self

	def to_cpu(self,fields=None):
<<<<<<< HEAD
		'''
		Send field data to the CPU

		Args:
			fields (list[str], optional) : list with names of the variables

		Returns:
			Dataset : self
=======
		r'''
		Move fields to the CPU.

		Args:
			fields (list, optional): Names of the fields to move; all of them when None (default: ``None``).

		Returns:
			Dataset: The dataset itself.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		fields = fields if not fields is None else self.fieldnames
		for key in fields:
			self._fieldict[key]['value'] = gpu_to_cpu(self._fieldict[key]['value'])
		return self

	def add_field(self,varname,ndim,var):
<<<<<<< HEAD
		'''
		Add a field to the dataset

		Args:
			varname (str): name of the field
			ndim (int) : number of dimensions of the field
			var (np.ndarray) : value of the field
=======
		r'''
		Add a field, or replace one with the same name.

		Args:
			varname (str): Name of the field.
			ndim (int): Number of components per point, interleaved in the rows.
			var (np.ndarray): Values (ndim*npoints,...).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		self._fieldict[varname] = {
			'ndim'  : ndim,
			'value' : var, 
		}

	def add_variable(self,varname,idim,var):
<<<<<<< HEAD
		'''
		Add a variable to the dataset

		Args:
			varname (str): name of the variable
			ndim (int) : number of dimensions of the variable
			var (np.ndarray) : value of the variable
=======
		r'''
		Add a variable, or replace one with the same name.

		Args:
			varname (str): Name of the variable.
			idim (int): Axis of the fields, after the points, that the variable spans.
			var (np.ndarray): Values of the variable.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		self._vardict[varname] = {
			'idim'  : idim,
			'value' : var, 
		}

	def split_data(self,var,ptrain=0.7,mode='reconstruct',seed=-1):
		r'''
		Random training, validation and test indices of a variable, stored as new variables.

		The indices are saved as the variables ``training_<var>``, ``validation_<var>``
		and ``test_<var>``. See math.data_splitting for the modes: ``'reconstruct'``
		samples the whole range in the three sets and ``'latest'`` keeps the last
		samples for testing.

		Args:
			var (str): Name of the variable to split.
			ptrain (float, optional): Fraction of samples used for training (default: ``0.7``).
			mode (str, optional): Splitting mode, ``'reconstruct'`` or ``'latest'`` (default: ``'reconstruct'``).
			seed (int, optional): Seed of the random generator; -1 picks a random seed (default: ``-1``).

		Returns:
			tuple[np.ndarray, np.ndarray, np.ndarray]: Indices of the training, validation and test samples.
		'''
		
		N    = len(self.vars[var]["value"])
		idim = self.vars[var]["idim"]
		trid, vaid, teid = data_splitting(N,ptrain,mode,seed=seed)
		self.add_variable('training_%s'%var,idim,trid)
		self.add_variable('validation_%s'%var,idim,vaid)
		self.add_variable('test_%s'%var,idim,teid)

		return trid, vaid, teid

	def mask_field(self, key, mask):
		r'''
		Columns of a field selected by a mask.

		Args:
			key (str): Name of the field.
			mask (np.ndarray or str): Indices or boolean mask of the columns, or the name of a variable that holds them.

		Returns:
			np.ndarray: Copy of the selected columns.
		'''
<<<<<<< HEAD
		Mask a field over a defined variable

		Args:
			key (str) : name of the variable
			mask : mask to apply

		Returns:	
			np.ndarray : the masked array
		'''
		mask = mask if mask is not str else self.get_variable(mask)
		return self[key][:,mask].copy()

	def append_variable(self,varname,var,**fieldict):
		'''
		Appends new timesteps to the dataset

		Args:
			varname (str) : name of the variable
			var (np.ndarray) : timesteps to append
=======
		mask = self.get_variable(mask) if isinstance(mask,str) else mask
		return self[key][:,mask].copy()

	def append_variable(self,varname,var,**fieldict):
		r'''
		Append new values to a variable and the matching slices to some fields.

		The variable is sorted after appending, and the fields are reordered along
		its axis with it.

		Args:
			varname (str): Name of the variable.
			var (np.ndarray): New values of the variable.
			**fieldict: New slices of the fields, ``name=values``, with the shape of the field except along the axis of the variable.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		# Add to variable vector
		self.vars[varname]['value'] = np.concatenate((self.vars[varname]['value'],var))
		# Sort ascendingly and retrieve sorting index (equal values keep their order)
		idx = np.argsort(self.vars[varname]['value'],kind='stable')
		self.vars[varname]['value'] = self.vars[varname]['value'][idx]
		idim = self.vars[varname]['idim']
		# Now concatenate and sort each field along the axis of the variable
		# (axis 0 holds the points, so variable idim is axis idim+1)
		for v in fieldict:
			self[v] = np.take(np.concatenate((self[v],fieldict[v]),axis=idim+1),idx,axis=idim+1)

	def select_random_sensors(self, nsensors, bounds, VARLIST, seed=-1):
<<<<<<< HEAD
		'''
		Generates a set of coordinates of ``nsensors`` random sensors inside the
		region defined by ``bounds``.
		Then for each sensor finds the nearest point from the dataset to get its
		coordinates and dataset value.
		It creates a new dataset containing all the sensor coordinates and
		values.

		Args:
			nsensors (int) : number of sensors
			bounds (np.ndarray) : bounds of the region
			VARLIST (list[str]) : list of variables to extract as sensors
			seed (int, optional) : seed the random engine. If negative (as
				default) no seeding is performed

		Returns:
			Dataset : with the data of the selected variables at the random sensors
		'''
		# Fix seed if user requested
		if seed > 0: np.random.seed(seed)
=======
		r'''
		New dataset with the points closest to random sensors inside a box.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35

		Args:
			nsensors (int): Number of sensors.
			bounds (np.ndarray): Box as [xmin, xmax, ymin, ymax] or [xmin, xmax, ymin, ymax, zmin, zmax].
			VARLIST (list): Names of the fields to copy to the new dataset.
			seed (int, optional): Seed of the random generator; -1 picks a random seed (default: ``-1``).

		Returns:
			Dataset: Dataset of the sensors, with its own partition table.
		'''
		# Obtain the indices of the sensors and to which rank
		# this index has been found
		idxsensors, ranksensors = find_random_sensors(bounds,self.xyz,nsensors,seed=seed)

		# Create a new partition table
		nparts   = MPI_SIZE
		Nsensors = len(idxsensors)
		points   = mpi_gather(Nsensors, all=True) if MPI_SIZE > 1 else np.array([Nsensors],dtype=np.int32)
		ids      = np.arange(1,nparts+1,dtype=np.int32)
		elements = np.zeros((MPI_SIZE,),dtype=np.int32)
		ptable   = PartitionTable(nparts,ids,elements,points,has_master=False)

		# Find which indices belong to the current rank
		myidx    = idxsensors[ranksensors == MPI_RANK]
		myxyz    = self.xyz[myidx] if len(myidx) > 0 else np.empty((0,self.xyz.shape[1]),self.xyz.dtype)

		# Initialize new dataset
		sp, ep   = ptable.partition_bounds(MPI_RANK)
		order    = np.linspace(start=sp,stop=ep-1,num=ep-sp,dtype=np.int32)
		sd       = self.__class__(xyz=myxyz,ptable=ptable,order=order,point=True,vars=self._vardict)
	
		# Fill in the fields
		for name in self.fieldnames:
			# Skip field that is not in the list
			if name not in VARLIST: continue
			# Add field: a field with ndim components stores the rows of point p
			# in ndim*p, ..., ndim*p + ndim-1
			ndim = self.fields[name]['ndim']
			rows = (ndim*np.asarray(myidx,dtype=np.int64)[:,None] + np.arange(ndim)).ravel()
			f    = self[name][rows] if len(myidx) > 0 else np.empty((0,self[name].shape[1]),self[name].dtype)
			sd.add_field(name,ndim,f)
		return sd

	@cr('Dataset.reshape')
	def reshape(self,field,info):
<<<<<<< HEAD
		'''
		Reshape a field for a single variable according to the info

		Args:
			field (np.ndarray) : field to reshape
			info (dict) : contains ``'ndim'`` the number of dimensions of
				``field``

		Returns:
			np.ndarray: The reshaped field array.
=======
		r'''
		Reshape a field with several components to one row per point.

		Args:
			field (np.ndarray): Field values (ndim*npoints,).
			info (dict): Field information, as returned by info.

		Returns:
			np.ndarray: Field as (npoints,ndim), or unchanged if it has one component.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		# Obtain number of points from the mesh
		npoints = len(self)
		# Only reshape the variable if ndim > 1
		return np.ascontiguousarray(field.reshape((npoints,info['ndim']),order='C') if info['ndim'] > 1 else field)

	@cr('Dataset.X')
	def X(self,*args,dtype=np.double):
<<<<<<< HEAD
		'''
		Return the X matrix for the selected fields

		Args:
			*args : ``None`` or strings of the variables to extract. If ``None``
				all the fields will be returned
			dtype : underlying type of the returned matrix
		Returns:
			X (np.ndarray) : contains all requested fields
=======
		r'''
		Snapshot matrix of some fields.

		The components of the fields are interleaved point by point, in the order of
		the fields and their components.

		Args:
			*args (str): Names of the fields; all of them when none is given.
			dtype (np.dtype, optional): Data type of the matrix (default: ``np.double``).

		Returns:
			np.ndarray: Matrix (nfields*npoints,...), with nfields the total number of components and one axis per variable.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		# Select all variables if none is provided
		fieldnames = self.fieldnames if len(args) == 0 else args
		# Compute the number of fields
		npoints = len(self)
		nfields = 0
		for f in fieldnames:
			nfields += self.fields[f]['ndim']
		dims = [nfields*npoints]
		# Variable order could be random, thus create a list of variable
		# names and their idim to order
		varls = np.array(list(self.varnames))
		ivars = np.array([self.vars[v]['idim'] for v in varls])
		idx   = np.argsort(ivars)
		# Order the variables
		varls = varls[idx]
		ivars = ivars[idx]
		# Loop the number of variables according to their idim
		# As minimum we will have 1 variable, thus idim=0. If 
		# we have idim > 0, this surely indicates a multi-dimensional
		# field
		varc = 0
		for v in varls:
			ivar   = self.vars[v]['idim']
			lvar   = len(self.vars[v]['value'])
			if ivar == varc:
				dims += [lvar]
				varc += 1
		# Create output array
		X = np.zeros(dims,dtype)
		# Populate output matrix
		ifield = 0
		for field in fieldnames:
			v = self.fields[field]
			for idim in range(v['ndim']):
				X[ifield:nfields*npoints:nfields] = v['value'][idim:v['ndim']*npoints:v['ndim']].astype(dtype)
				ifield += 1
		return X

	@cr('Dataset.save')
	def save(self,fname,**kwargs):
<<<<<<< HEAD
		'''
		Store the field in various formats.

		Args:
			fname (str) : File name
			**kwargs :
				- 'mode' (str) : ``'w'`` for overwrite (default) and ``'a'`` for
					append.
				- 'mpio' (bool) : ``True`` (default) for parallel and ``False``
					for serial.
				- 'nopartition' (bool) : ``True`` to not store the partition table
				  and ``False`` (default) to store it.
				- The rest of arguments are forwarded to ``io.h5_save_dset`` or
				  ``io.h5_append_dset``.
=======
		r'''
		Save the dataset; the format comes from the extension (.pkl or .h5).

		Args:
			fname (str): Path of the file.
			**kwargs: For h5 files: ``mode`` (``'w'``, or ``'a'`` when the file exists), ``mpio`` (parallel IO, default True), ``nopartition`` (save without repeated points, so any number of ranks can read the file, default False), ``append`` (add the variables and fields as a new part of the dataset, default False), ``resizable`` (with ``append=True``, keep the regular ``VARIABLES`` and ``FIELDS`` groups and grow their resizable datasets instead of writing a new numbered group, default False) and ``total_size`` (with ``resizable=True``, number of entries to reserve along the append dimension; only written entries are loaded and the datasets can still grow past it, default None).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		# Guess format from extension
		fmt = os.path.splitext(fname)[1][1:] # skip the .
		# Pickle format
		if fmt.lower() == 'pkl': 
			io.pkl_save(fname,self)
		# H5 format
		if fmt.lower() == 'h5':
			# Set default parameters
			if not 'mode' in kwargs.keys():        kwargs['mode']        = 'w' if not os.path.exists(fname) else 'a'
			if not 'mpio' in kwargs.keys():        kwargs['mpio']        = True
			if not 'nopartition' in kwargs.keys(): kwargs['nopartition'] = False
			# Select the append layout
			append     = kwargs.pop('append',False)
			resizable  = kwargs.pop('resizable',False)
			total_size = kwargs.pop('total_size',None)
			if resizable and not append:
				raiseError('resizable requires append=True!')
			if total_size is not None and not resizable:
				raiseError('total_size requires resizable=True!')
			# Append or save
			if not append:
				io.h5_save_dset(fname,self.xyz,self.vars,self.fields,self.ordering,self.point,self.partition_table,**kwargs)
			elif resizable:
				io.h5_append_dset_resizable(fname,self.xyz,self.vars,self.fields,self.ordering,self.point,self.partition_table,append_total_size=total_size,**kwargs)
			else:
				io.h5_append_dset(fname,self.xyz,self.vars,self.fields,self.ordering,self.point,self.partition_table,**kwargs)

	@classmethod
	@cr('Dataset.load')
	def load(cls,fname,**kwargs):
<<<<<<< HEAD
		'''
		Load a field from various formats.

		Args:
			fname (str) : File name
			**kwargs :
				- 'mpio' (bool) : ``True`` (default) for parallel and ``False``
					for serial.
				- The rest of arguments are forwarded to ``io.h5_load_dset``.
=======
		r'''
		Load a dataset; the format comes from the extension (.pkl or .h5).

		Args:
			fname (str): Path of the file.
			**kwargs: For h5 files: ``ptable`` (partition table to read the data with) and ``mpio`` (parallel IO, default True).

		Returns:
			Dataset: The loaded dataset.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		# Guess format from extension
		fmt = os.path.splitext(fname)[1][1:] # skip the .
		# Pickle format
		if fmt.lower() == 'pkl': 
			return io.pkl_load(fname)
		# H5 format
		if fmt.lower() == 'h5':
			if not 'mpio' in kwargs.keys(): kwargs['mpio'] = True
			xyz, order, point, ptable, varDict, fieldDict = io.h5_load_dset(fname,**kwargs)
			return cls(xyz,ptable,varDict,order, point, **fieldDict)
		raiseError('Cannot load file <%s>!'%fname)

	# Properties
	@property
	def xyz(self):
		r'''np.ndarray: Local point coordinates (npoints,ndim).'''
		return self._xyz
	@property
	def x(self):
		r'''np.ndarray: Local x coordinates (npoints,).'''
		return self._xyz[:,0]
	@property
	def y(self):
		r'''np.ndarray: Local y coordinates (npoints,).'''
		return self._xyz[:,1]
	@property
	def z(self):
		r'''np.ndarray: Local z coordinates (npoints,).'''
		return self._xyz[:,2]

	@property
	def ordering(self):
		r'''np.ndarray: Global index of each local point (npoints,).'''
		return self._order
	@property
	def point(self):
		r'''bool: Whether the data is on points (True) or cells (False).'''
		return self._point
	@property
	def partition_table(self):
		r'''PartitionTable: Partition table of the data.'''
		return self._ptable

	@property
	def vars(self):
		r'''dict: Variables, ``{'name': {'idim': int, 'value': np.ndarray}}``.'''
		return self._vardict
	@property
	def varnames(self):
		r'''list: Names of the variables.'''
		return list(self._vardict.keys())

	@property
	def fields(self):
		r'''dict: Fields, ``{'name': {'ndim': int, 'value': np.ndarray}}``.'''
		return self._fieldict
	@property
	def fieldnames(self):
		r'''list: Names of the fields.'''
		return list(self._fieldict.keys())
