#!/usr/bin/env python
#
# Example of the Cholesky decomposition of a matrix.
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


A = np.array([
	[1  + 1*1j, 1 + 6*1j, 1 + 2*1j],
	[-5 + 3*1j, 2 + 3*1j, 4 + 1*1j],
	[1  + 4*1j, 5 + 7*1j, 3 + 8*1j]])
B = np.matmul(A, np.transpose(np.conjugate(A))) # Hermitian positive definite
pyLOM.pprint(0,'Matrix to factorize: \n', B)

Bchol = np.linalg.cholesky(B)
pyLOM.pprint(0,'Cholesky NumPy: \n', Bchol)

BpyLOM = pyLOM.math.cholesky(B)
pyLOM.pprint(0,'Cholesky pyLOM: \n', BpyLOM)
pyLOM.pprint(0,'Largest difference: %e'%np.abs(BpyLOM - Bchol).max())


pyLOM.cr_info()
