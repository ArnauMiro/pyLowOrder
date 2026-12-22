#!/usr/bin/env python
#
# Example of the matrix product with real and complex numbers.
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Real matrices
A = np.array([
	[1 , 1, 1],
	[-5, 2, 4],
	[1 , 5, 3],
	[4 , 3, 8],
	[6 , 4, 2]], np.double, order = 'C')
B = np.array([
	[1 , 1, 1, 2],
	[-5, 2, 4, 5],
	[1 , 5, 3, 4]], np.double, order = 'C')

Cnp = np.matmul(A, B)
pyLOM.pprint(0,'NumPy: \n', Cnp)
C = pyLOM.math.matmul(A, B)
pyLOM.pprint(0,'pyLOM: \n', C)
pyLOM.pprint(0,'Largest difference: %e'%np.abs(C - Cnp).max())


## Complex matrices
A = np.array([
	[1  + 5*1j, 1 + 6*1j, 1 + 3*1j],
	[-5 + 3*1j, 2 + 2*1j, 4 + 9*1j],
	[1  + 2*1j, 5 + 7*1j, 3 + 4*1j],
	[4  + 3*1j, 3 + 1*1j, 8 + 6*1j],
	[6  - 1*1j, 4 + 2*1j, 2 + 9*1j]], np.complex128, order = 'C')
B = np.array([
	[1  + 5*1j, 1 + 6*1j, 1 + 3*1j, 2 + 6*1j],
	[-5 + 3*1j, 2 + 2*1j, 4 + 9*1j, 5 + 7*1j],
	[1  + 2*1j, 5 + 7*1j, 3 + 4*1j, 4 + 8*1j]], np.complex128, order = 'C')

Cnp = np.matmul(A, B)
pyLOM.pprint(0,'NumPy: \n', Cnp)
C = pyLOM.math.matmul(A, B)
pyLOM.pprint(0,'pyLOM: \n', C)
pyLOM.pprint(0,'Largest difference: %e'%np.abs(C - Cnp).max())


pyLOM.cr_info()
