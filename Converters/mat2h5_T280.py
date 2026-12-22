#!/usr/bin/env python
#
# Conversor of MAT file to HDF5 file.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np, h5py
import pyLOM


## Parameters
MATFILE = os.path.join('DATA','Tensor_re280.mat')
OUTFILE = os.path.join('DATA','Tensor_re280.h5')
DT      = 1.
DIMSX   = 0., 10.
DIMSY   = -2., 2.
DIMSZ   = 0., 1.67


## Load MAT file
f   = h5py.File(MATFILE,'r')
mat = { k:np.array(v) for k,v in f.items() }
f.close()

tensor = np.ascontiguousarray(np.transpose(mat['Tensor'],(4,3,2,1,0)))
[ndim,nx,ny,nz,nt] = tensor.shape


## Build mesh information dictionary
mesh = pyLOM.Mesh.new_struct3D(nx+1,ny+1,nz+1,None,None,None,DIMSX,DIMSY,DIMSZ)
pyLOM.pprint(0,mesh)


## Create partition table
ptable = pyLOM.PartitionTable.new(1,mesh.ncells,mesh.npoints)
mesh.partition_table = ptable
pyLOM.pprint(0,ptable)


## Build time instants
time = DT*np.arange(nt) + DT
time = time[280:400]
nt   = time.shape[0]


## Obtain 3D velocity field
npoints = nx*ny*nz
VELOC = np.zeros((3*nx*ny*nz,nt),dtype=np.double)
VELOC[:3*npoints:3,:]  = tensor[0,:,:,:,280:400].reshape((nx*ny*nz,nt),order='C')
VELOC[1:3*npoints:3,:] = tensor[1,:,:,:,280:400].reshape((nx*ny*nz,nt),order='C')
VELOC[2:3*npoints:3,:] = tensor[2,:,:,:,280:400].reshape((nx*ny*nz,nt),order='C')


## Create dataset for pyLOM
d = pyLOM.Dataset(xyz=mesh.xyzc, ptable=ptable, order=mesh.cellOrder, point=False,
	# Add the time as the only variable
	vars  = {'time':{'idim':0,'value':time}},
	# Now add all the arrays to be stored in the dataset
	# It is important to convert them as C contiguous arrays
	VELOC = {'ndim':3,'value':VELOC},
)
pyLOM.pprint(0,d)

mesh.save(OUTFILE,mode='w') # Store the mesh, overwrite
d.save(OUTFILE)             # Store dataset, append


pyLOM.cr_info()
