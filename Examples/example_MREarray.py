#!/usr/bin/env python
#
# Example of the relative error along an axis (MRE_array),
# with the data distributed over the ranks.
#
# Last revision: 17/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Reference: relative error sqrt(sum((A-B)^2)/sum(A^2)) along an axis, A the reference
def MRE_array(A,B,axis):
	return np.sqrt(np.sum((A-B)**2,axis=axis)/np.sum(A**2,axis=axis))


## Parameters
m = 12            # number of rows
n = 283           # number of columns
dtype = np.double # np.float32 or np.double
noise_scale = 1.0 # magnitude of the perturbation
random_seed = 42  # seed of the random data


## Generate the data, the same on every rank
rng = np.random.default_rng(random_seed)
A   = rng.random((m,n),dtype=dtype)
B   = A + 0.5*noise_scale*rng.random((m,n),dtype=dtype)


## Each rank holds some rows of A and B
istart, iend = pyLOM.utils.worksplit(0,m,pyLOM.utils.MPI_RANK,nWorkers=pyLOM.utils.MPI_SIZE)
Ai = np.ascontiguousarray(A[istart:iend])
Bi = np.ascontiguousarray(B[istart:iend])


## Error of each row (axis 1): each rank gets its own rows
out = pyLOM.utils.mpi_gather(pyLOM.math.MRE_array(Ai,Bi,axis=1),root=0)
ref = MRE_array(A,B,1)
pyLOM.pprint(0,'Error per row:',out.shape if pyLOM.utils.is_rank_or_serial(0) else '',flush=True)
pyLOM.pprint(0,'Largest difference with numpy:',np.abs(out-ref).max() if pyLOM.utils.is_rank_or_serial(0) else '',flush=True)


## Error of each column (axis 0): added up over the ranks, the same on every rank
out = pyLOM.math.MRE_array(Ai,Bi,axis=0)
ref = MRE_array(A,B,0)
pyLOM.pprint(0,'Error per column:',out.shape,flush=True)
pyLOM.pprint(0,'Largest difference with numpy:',np.abs(out-ref).max(),flush=True)


pyLOM.cr_info()
