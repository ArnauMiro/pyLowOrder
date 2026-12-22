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
MATFILE = os.path.join('DATA','jetLES.mat')
OUTFILE = os.path.join('DATA','jetLES.h5')


## Load MAT file
f   = h5py.File(MATFILE,'r')
mat = { k:np.array(v) for k,v in f.items() }
f.close()
DT  = float(mat['dt'].item()) # the mat values are 1x1 arrays


## Build mesh information dictionary
nx, ny = int(mat['nx'].item()),int(mat['nr'].item())
x = np.unique(mat['x'])
y = np.unique(mat['r'])
mesh = pyLOM.Mesh.new_struct2D(nx,ny,x,y,None,None)
pyLOM.pprint(0,mesh)


## Create partition table
ptable = pyLOM.PartitionTable.new(1,mesh.ncells,mesh.npoints)
mesh.partition_table = ptable
pyLOM.pprint(0,ptable)


## Create dataset for pyLOM
d = pyLOM.Dataset(xyz=mesh.xyz, ptable=ptable, order=mesh.pointOrder, point=True,
	# Add the time as the only variable
	vars  = {'time':{'idim':0,'value':DT*np.arange(mat['p'].shape[2])+0.04}},
	# Now add all the arrays to be stored in the dataset
	# It is important to convert them as C contiguous arrays
	PRESS = {'ndim':1,'value':np.ascontiguousarray(mat['p'].reshape((mesh.npoints, 5000)).astype(np.double))},
)
pyLOM.pprint(0,d)

mesh.save(OUTFILE,mode='w') # Store the mesh, overwrite
d.save(OUTFILE)             # Store dataset, append


pyLOM.cr_info()
