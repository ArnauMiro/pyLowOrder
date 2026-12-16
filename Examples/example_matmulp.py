#!/usr/bin/env python
#
# Example of the matrix product of matrices distributed over the MPI ranks.
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Matrices to multiply, A^T B
A = np.array([
	[1,  1, 1, 2],
	[-5, 2, 4, 8]], order = 'C', dtype = np.double)
B = np.array([
	[3, 2, 9, 4],
	[8, 6, 1, 7]], order = 'C', dtype = np.double)


## Distribute the rows of A and B over the ranks
# Each rank holds some rows of A and B, so some columns of A^T
Ai = pyLOM.utils.mpi_scatter(A, root = 0, do_split = True)
Ai = pyLOM.math.transpose(Ai) # local columns of A^T, C contiguous
Bi = pyLOM.utils.mpi_scatter(B, root = 0, do_split = True)


## NumPy: local products summed over the ranks
Caux = np.matmul(Ai, Bi)
Cnp  = pyLOM.utils.mpi_reduce(Caux, root = 0, op = 'sum', all = True)
pyLOM.pprint(0,'NumPy: \n', Cnp)


## pyLOM: matmulp sums the partial products over the ranks
C = pyLOM.math.matmulp(Ai, Bi)
pyLOM.pprint(0,'pyLOM: \n', C)
pyLOM.pprint(0,'Largest difference with A^T B: %e'%np.abs(C - A.T@B).max())


pyLOM.cr_info()
