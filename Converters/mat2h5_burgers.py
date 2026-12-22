#!/usr/bin/env python
#
# Conversor of the Burgers equation reference solution (MAT file)
# to HDF5 file.
#
# The MAT file is burgers_shock.mat from the PINNs repository of M. Raissi:
# https://github.com/maziarraissi/PINNs/tree/master/appendix/Data
# It holds the solution u(x,t) of u_t + u u_x = (0.01/pi) u_xx on x in [-1,1],
# t in [0,0.99], with u(x,0) = -sin(pi x) and u(-1,t) = u(1,t) = 0.
#
# Last revision: 18/12/2026
import numpy as np
from scipy.io import loadmat

import pyLOM


## Parameters
MATFILE = './DATA/burgers_shock.mat'
OUTFILE = './DATA/BURGERS.h5'


## Load MAT file
mat  = loadmat(MATFILE)
x    = mat['x'].ravel().astype(np.double) # 256 points in [-1,1]
time = mat['t'].ravel().astype(np.double) # 100 instants in [0,0.99]
u    = np.real(mat['usol']).astype(np.double) # u(x,t), stored as complex in the MAT file with zero imaginary part


## Create partition table: one partition with all the points
ptable = pyLOM.PartitionTable.new(1,x.shape[0]-1,x.shape[0])
print(ptable)


## Create dataset for pyLOM: the points on the x axis
xyz = np.zeros((x.shape[0],3),dtype=np.double)
xyz[:,0] = x
d = pyLOM.Dataset(xyz=xyz, ptable=ptable, order=np.arange(x.shape[0]), point=True,
	# Add the time as the only variable
	vars = {'time':{'idim':0,'value':time}},
	# Solution as a C contiguous array (points, instants)
	u    = {'ndim':1,'value':np.ascontiguousarray(u)},
)
print(d)

d.save(OUTFILE,nopartition=True,mode='w') # Store dataset, overwrite

pyLOM.cr_info()
