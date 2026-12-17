#!/usr/bin/env python
#
# Example of gathering a matrix distributed by rows over the ranks,
# with a different number of rows on each rank.
#
# Last revision: 17/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Parameters
N = 4 # number of columns, the same on every rank


## Local matrix: rank r holds 2*(r+1) rows filled with its rank
Mi = 2*(pyLOM.utils.MPI_RANK+1)
Ai = np.full((Mi,N),pyLOM.utils.MPI_RANK,dtype=np.float32)
pyLOM.pprint(-1,'Ai shape:',Ai.shape,flush=True)


## Number of rows of every rank, on every rank
rows = pyLOM.utils.mpi_gather(Mi,all=True)
pyLOM.pprint(0,'Rows of each rank:',rows,flush=True)


## Gather the matrix on rank 0, the rows joined in rank order
A = pyLOM.utils.mpi_gather(Ai,root=0)
if pyLOM.utils.is_rank_or_serial(0):
	print('A shape on rank 0:',A.shape)
	print('Rank of each row:',A[:,0].astype(int))


## Gather the matrix on every rank
A = pyLOM.utils.mpi_gather(Ai,all=True)
pyLOM.pprint(-1,'A shape:',A.shape,flush=True)


pyLOM.cr_info()
