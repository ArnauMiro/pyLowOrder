#!/usr/bin/env python
#
# Example of the complex conjugate.
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


V  = np.array([
	[5.+3.*1j, 8.+5.*1j, 9.-2.*1j, 12.+4.*1j],
	[5.+3.*1j, 8.+5.*1j, 9.-2.*1j, 12.+4.*1j]
])
pyLOM.pprint(0,'Original: \n', V)

Vconj = pyLOM.math.conj(V)
pyLOM.pprint(0,'Conjugate: \n', Vconj)
pyLOM.pprint(0,'Largest difference with NumPy: %e'%np.abs(Vconj - np.conj(V)).max())

# The conjugate of a real array is a copy of it
pyLOM.pprint(0,'Conjugate of a real array: \n', pyLOM.math.conj(V.real.copy()))


pyLOM.cr_info()
