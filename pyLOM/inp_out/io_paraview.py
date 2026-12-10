#!/usr/bin/env python
#
# pyLOM, IO
#
# Output for ParaView readable formats
#
# Last rev: 18/09/2024

import os, numpy as np

from .io_vtkh5      import vtkh5_save_mesh, vtkh5_link_mesh, vtkh5_save_field
from ..utils.cr     import cr
from ..utils.errors import raiseError


VTKHDF_MESH_FMT         = '%s-mesh.vtkhdf'
VTKHDF_FIELD_FMT        = '%s-%08d.vtkhdf'
VTKHDF_MESH_FMT_LEGACY  = '%s-mesh-vtk.hdf'
VTKHDF_FIELD_FMT_LEGACY = '%s-%08d-vtk.hdf'


@cr('Writer.write')
def pv_writer(Mesh,Dataset,casestr,basedir='./',idim=0,instants=[0],times=[0.],vars=[],fmt='vtkh5',mode='w',legacy=True):
	r'''
	Write a mesh and some fields in a format ParaView can read.

	Unlike Dataset.save, which stores the data to recover it later, this only
	writes output for visualization: one mesh file and one file per instant
	that links it.

	Args:
		Mesh (Mesh): Mesh of the data.
		Dataset (pyLOM.Dataset): Dataset with the fields.
		casestr (str): Name of the case, used in the file names.
		basedir (str, optional): Output directory, created if needed (default: ``'./'``).
		idim (int, optional): Axis of the fields, after the points, that the instants index (default: ``0``).
		instants (list, optional): Instants to write (default: ``[0]``).
		times (list, optional): Time of each instant (default: ``[0.]``).
		vars (list, optional): Names of the fields to write (default: ``[]``).
		fmt (str, optional): Output format; only ``'vtkh5'`` (or ``'vtkhdf'``) (default: ``'vtkh5'``).
		mode (str, optional): Mode to open the files (default: ``'w'``).
		legacy (bool, optional): Use the legacy file names, ``<case>-mesh-vtk.hdf`` and ``<case>-<instant>-vtk.hdf``, instead of ``.vtkhdf`` (default: ``True``).
	'''
	os.makedirs(basedir,exist_ok=True)
	if fmt.lower() in ['vtkh5','vtkhdf']:
		VTKHDF5Writer(Mesh,Dataset,casestr,basedir,instants,times,vars,idim,mode,legacy)
	else:
		raiseError('Format <%s> not implemented!'%fmt)


def VTKHDF5Writer(mesh,dset,casestr,basedir,instants,times,varnames,idim,mode,legacy):
	r'''
	Write a mesh and some fields to VTKHDF files.

	Args:
		mesh (Mesh): Mesh of the data.
		dset (pyLOM.Dataset): Dataset with the fields.
		casestr (str): Name of the case.
		basedir (str): Output directory.
		instants (list): Instants to write.
		times (list): Time of each instant.
		varnames (list): Names of the fields to write.
		idim (int): Axis of the fields, after the points, that the instants index.
		mode (str): Mode to open the files.
		legacy (bool): Use the legacy file names.
	'''
	vtkh5_mesh_fmt  = VTKHDF_MESH_FMT_LEGACY  if legacy else VTKHDF_MESH_FMT
	vtkh5_field_fmt = VTKHDF_FIELD_FMT_LEGACY if legacy else VTKHDF_FIELD_FMT
	# Create a mesh file
	meshname = os.path.join(basedir,vtkh5_mesh_fmt%(casestr))
	# We set the mode at vtkh5_save_mesh as it will create the file
	vtkh5_save_mesh(meshname,mesh,mesh.partition_table,mode=mode)
	# Loop the instants
	for instant, time in zip(instants,times):
		fieldname = os.path.join(basedir,vtkh5_field_fmt%(casestr,instant))
		# Link the mesh on the file
		# We set the mode at vtkh5_link_mesh as it will create the file
		vtkh5_link_mesh(fieldname,os.path.join('.',vtkh5_mesh_fmt%casestr),mode=mode)
		# Write the data on the file
		varDict = {}
		for v in varnames:
			sliced     = tuple([np.s_[:]] + [0 if i != idim else instant for i in range(len(dset[v].shape)-1)])
			varDict[v] = mesh.reshape_var(dset[v][sliced],dset.info(v))
		# Save field must append to the existing file
		vtkh5_save_field(fieldname,instant,time,dset.point,varDict,mesh.partition_table,mode='a')
