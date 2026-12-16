#!/usr/bin/env python
#
# Example of the transpose of a matrix.
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


A = np.array([
	[1,  6, 2,  9],
	[-5, 3, 4, -8],
	[4,  7, 8,  3]], dtype = np.double)
pyLOM.pprint(0,'Matrix to transpose: \n', A)

Bnp = np.transpose(A)
pyLOM.pprint(0,'Transpose NumPy: \n', Bnp)

# pyLOM returns a C contiguous copy, as the compiled routines need
BpyLOM = pyLOM.math.transpose(A)
pyLOM.pprint(0,'Transpose pyLOM: \n', BpyLOM)
pyLOM.pprint(0,'Largest difference: %e, C contiguous: %s'%(np.abs(BpyLOM - Bnp).max(),BpyLOM.flags.c_contiguous))


pyLOM.cr_info()
