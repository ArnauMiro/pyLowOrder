#!/usr/bin/env python
#
# Example of the QR factorization, in serial and in parallel (TSQR).
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Matrix A (12x3), the same on every rank
# The TSQR needs at least as many rows as columns on each rank: this one runs on up to 4 ranks
A = np.random.default_rng(0).standard_normal((12,3))


## Serial QR on rank 0
if pyLOM.utils.is_rank_or_serial(0):
	# NumPy
	Qnp, Rnp = np.linalg.qr(A)
	# pyLOM: the diagonal of R is made non negative, so the factors can differ from
	# the NumPy ones by the sign of some columns of Q and rows of R
	Q, R = pyLOM.math.qr(A)
	print('pyLOM QR:')
	print(Q.shape,R.shape)
	print('R:\n',R)
	print('Largest entry of Q R - A:',np.abs(Q@R - A).max())
	print('Largest difference with the NumPy R, up to the signs:',np.abs(R - np.sign(np.diag(Rnp))[:,None]*Rnp).max())


## Parallel TSQR: each rank holds some rows of A
istart, iend = pyLOM.utils.worksplit(0,A.shape[0],pyLOM.utils.MPI_RANK,nWorkers=pyLOM.utils.MPI_SIZE)
Ai     = np.ascontiguousarray(A[istart:iend])
Qi, R  = pyLOM.math.tsqr(Ai) # local rows of Q and the whole R on every rank
Q      = pyLOM.utils.mpi_gather(Qi,root=0)
if pyLOM.utils.is_rank_or_serial(0):
	print('pyLOM TSQR:')
	print(Q.shape,R.shape)
	print('R:\n',R)
	print('Largest entry of Q R - A:',np.abs(Q@R - A).max())


pyLOM.cr_info()
