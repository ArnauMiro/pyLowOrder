#!/usr/bin/env python
#
# Example of the root mean square error of two matrices distributed over the ranks.
#
# Last revision: 17/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Matrices to compare (8x2), the same on every rank
A = np.array([[1,2],[3,4],[5,6],[7,8],[9,10],[11,12],[13,14],[15,16]],dtype=np.double)
B = np.array([[1,6],[3,4],[10,6],[7,8],[9,11],[11,12],[12,14],[15,16]],dtype=np.double)


## Each rank holds some rows of A and B
istart, iend = pyLOM.utils.worksplit(0,A.shape[0],pyLOM.utils.MPI_RANK,nWorkers=pyLOM.utils.MPI_SIZE)
Ai = np.ascontiguousarray(A[istart:iend])
Bi = np.ascontiguousarray(B[istart:iend])


## RMSE over all the ranks, the same on every rank
rel = pyLOM.math.RMSE(Ai,Bi)                # sqrt(sum((A-B)^2)/sum(A^2))
ab  = pyLOM.math.RMSE(Ai,Bi,relative=False) # sqrt(mean((A-B)^2))
pyLOM.pprint(0,'pyLOM relative RMSE: ',rel,flush=True)
pyLOM.pprint(0,'numpy relative RMSE: ',np.sqrt(np.sum((A-B)**2)/np.sum(A**2)),flush=True)
pyLOM.pprint(0,'pyLOM RMSE:          ',ab,flush=True)
pyLOM.pprint(0,'numpy RMSE:          ',np.sqrt(np.mean((A-B)**2)),flush=True)


pyLOM.cr_info()
