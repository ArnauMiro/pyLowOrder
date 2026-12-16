#!/usr/bin/env python
#
# Example of how to build a pyLOM dataset from numpy arrays,
# distributed over the MPI ranks, and save it.
#
# Last revision: 16/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Parameters
OUTDIR = 'out'


## Synthetic data
#
# This is the data you want to perform ML on, i.e., the cooling function
# or the Cp on the airfoil example
K = np.array([[[1,2,3,4],[5,6,7,8],[9,10,11,12]],[[13,14,15,16],[17,18,19,20],[21,22,23,24]]],np.float32).T
pyLOM.pprint(0,'K:',K.shape) # (4, 3, 2)

# So the first dimension, 4, are the xyz positions
# then xyz must have length (4,3) or (4,2) in 2D
xyz = np.array([[1,19,12],[1,20,12],[2,5,11],[3,6,11]],np.float32)
pyLOM.pprint(0,'xyz:',xyz.shape) # (4, 3)

# For the point order array we simply numerate our
# points consecutively
pointO = np.arange(xyz.shape[0])
pyLOM.pprint(0,'pointO:',pointO.shape) # (4,)

# Now we are missing two variables of size (3,) and (2,)
# for this example we will call them `var1` and `var2`
var1 = np.array([20,30,40],np.float32)
pyLOM.pprint(0,'var1:',var1.shape) # (3,)
var2 = np.array([200,300],np.float32)
pyLOM.pprint(0,'var2:',var2.shape) # (2,)


## Create a partition table
# The number of points is simply the first dimension
# of K and xyz
npoints = xyz.shape[0]
# Here we create a table with one partition per rank, each with
# the same number of points and elements (i.e., a cloud of points)
ptable  = pyLOM.PartitionTable.new(pyLOM.utils.MPI_SIZE,npoints,npoints)
pyLOM.pprint(0,ptable)
# Each rank keeps the points of its own partition
istart, iend = ptable.partition_bounds(pyLOM.utils.MPI_RANK)
xyz, pointO, K = xyz[istart:iend], pointO[istart:iend], K[istart:iend]


## Create a pyLOM dataset
# Now we can arrange the dataset
# In this example, it is indifferent if we treat the data as
# points or cells. For simplicity we will assume the data to
# be points.
d = pyLOM.Dataset(xyz=xyz,ptable=ptable,order=pointO,point=True,
	# Add the variables as a dictionary associated with
	# their dimensions on the matrix K
	vars  = {
		# We associate var1 to the first dimension of K after the
		# points, i.e., idim = 0 as dimension 0 of K is always the
		# number of points
		'var1' : {'idim':0,'value':var1},
		# We associate var2 to the next dimension of K, i.e.,
		# idim = 1
		'var2' : {'idim':1,'value':var2},
	},
	# Now we add the fields, i.e., the actual data to compute
	# things. So K has ndim = 1 as there is only one field
	K = {'ndim':1,'value':K}
)
pyLOM.pprint(0,d)

# Now we store the dataset
# we make sure to activate mode = 'w' to overwrite
# any possible early results
os.makedirs(OUTDIR,exist_ok=True)
d.save(os.path.join(OUTDIR,'example_dataset.h5'),mode='w')


## Print timings
pyLOM.cr_info()
