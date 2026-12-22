#!/usr/bin/env python
#
# Conversor of MAT file to HDF5 file.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
from scipy.io import loadmat

import pyLOM


## Parameters
MATFILE = os.path.join('DATA','CYLINDER_ALL.mat')
OUTFILE = os.path.join('DATA','CYLINDER.h5')
DT      = 0.2
DIMSX   = -1., 8.
DIMSY   = -2., 2.


## Load MAT file
mat = loadmat(MATFILE)


## Create the mesh
nx, ny = int(mat['ny'].item())+1,int(mat['nx'].item())+1 # wrong in the mat file; .item() as the mat values are 1x1 arrays
mesh = pyLOM.Mesh.new_struct2D(nx,ny,None,None,DIMSX,DIMSY)
pyLOM.pprint(0,mesh)


## Create partition table
ptable = pyLOM.PartitionTable.new(1,mesh.ncells,mesh.npoints)
mesh.partition_table = ptable
pyLOM.pprint(0,ptable)

# Build time instants
time = DT*np.arange(mat['UALL'].shape[1])

# Build velocity as a 2D array
VELOC = np.zeros((2*mesh.ncells,time.shape[0]),dtype=np.double)
VELOC[:2*mesh.ncells:2,:]  = np.ascontiguousarray(mat['UALL'].astype(np.double))
VELOC[1:2*mesh.ncells:2,:] = np.ascontiguousarray(mat['VALL'].astype(np.double))

VORTI = np.zeros((1*mesh.ncells,time.shape[0]),dtype=np.double)
VORTI[:,:] = np.ascontiguousarray(mat['VORTALL'].astype(np.double))

VELOX = np.zeros((1*mesh.ncells,time.shape[0]),dtype=np.double)
VELOX[:,:] = np.ascontiguousarray(mat['UALL'].astype(np.double))


## Create dataset for pyLOM
d = pyLOM.Dataset(xyz=mesh.xyzc, ptable=ptable, order=mesh.cellOrder, point=False,
	# Add the time as the only variable
	vars  = {'time':{'idim':0,'value':time}},
	# Now add all the arrays to be stored in the dataset
	# It is important to convert them as C contiguous arrays
	VELOC = {'ndim':2,'value':VELOC},
	VELOX = {'ndim':1,'value':VELOX},
	VORTI = {'ndim':1,'value':VORTI},
)
pyLOM.pprint(0,d)

mesh.save(OUTFILE,mode='w') # Store the mesh, overwrite
d.save(OUTFILE)             # Store dataset, append

pyLOM.cr_info()
