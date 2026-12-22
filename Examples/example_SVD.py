#!/usr/bin/env python
#
# Example of the singular value decomposition, in serial and in parallel (TSQR SVD).
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Matrix A (12x3), the same on every rank
# The TSQR needs at least as many rows as columns on each rank: this one runs on up to 4 ranks
A = np.random.default_rng(0).standard_normal((12,3))


## Serial SVD on rank 0
if pyLOM.utils.is_rank_or_serial(0):
	# NumPy
	Unp, Snp, VTnp = np.linalg.svd(A,full_matrices=False)
	print('NumPy singular values:',Snp)
	# pyLOM: the entry of largest modulus of each row of VT is made positive, so the
	# singular vectors can differ from the NumPy ones by their sign
	U, S, VT = pyLOM.math.svd(A)
	print('pyLOM SVD:')
	print(U.shape,S.shape,VT.shape)
	print('Singular values:',S)
	print('Largest entry of U S VT - A:',np.abs((U*S)@VT - A).max())


## Parallel TSQR SVD: each rank holds some rows of A
istart, iend = pyLOM.utils.worksplit(0,A.shape[0],pyLOM.utils.MPI_RANK,nWorkers=pyLOM.utils.MPI_SIZE)
Ai         = np.ascontiguousarray(A[istart:iend])
Ui, S, VT  = pyLOM.math.tsqr_svd(Ai) # local rows of U, and S and VT on every rank
U          = pyLOM.utils.mpi_gather(Ui,root=0)
if pyLOM.utils.is_rank_or_serial(0):
	print('pyLOM TSQR SVD:')
	print(U.shape,S.shape,VT.shape)
	print('Singular values:',S)
	print('Largest entry of U S VT - A:',np.abs((U*S)@VT - A).max())


pyLOM.cr_info()
