#!/usr/bin/env python
#
# Example of the inverse of the Cholesky factor of a matrix.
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


## NumPy
Bchol = np.linalg.cholesky(B)
Binv  = np.linalg.inv(Bchol)


## pyLOM
BpyLOM  = pyLOM.math.cholesky(B)
BipyLOM = pyLOM.math.inv(BpyLOM)

pyLOM.pprint(0,'Cholesky NumPy: \n', Bchol)
pyLOM.pprint(0,'Cholesky pyLOM: \n', BpyLOM)
pyLOM.pprint(0,'Inverse NumPy: \n', Binv)
pyLOM.pprint(0,'Inverse pyLOM: \n', BipyLOM)
pyLOM.pprint(0,'Largest difference in Cholesky: %e'%np.abs(BpyLOM - Bchol).max())
pyLOM.pprint(0,'Largest difference in inverse:  %e'%np.abs(BipyLOM - Binv).max())


pyLOM.cr_info()
