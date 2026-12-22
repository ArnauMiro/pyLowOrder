#!/usr/bin/env python
#
# Example of the eigenvalues and eigenvectors of a matrix.
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


A = np.array([[-5, 4, -3, 2], [-8, -6, 2, 1], [-9, 4, 3, 6], [7, 5, 3, -1]],dtype=np.double)
pyLOM.pprint(0,'A:\n',A)


## NumPy
w,v = np.linalg.eig(A)
pyLOM.pprint(0,'NumPy:')
pyLOM.pprint(0,w.shape,w)
pyLOM.pprint(0,v.shape,v)


## pyLOM: real and imaginary parts of the eigenvalues and the eigenvectors
# The entry of largest modulus of each eigenvector is made real and positive,
# so the eigenvectors can differ from the NumPy ones by a phase
delta,w,v = pyLOM.math.eigen(A)
pyLOM.pprint(0,'pyLOM:')
pyLOM.pprint(0,delta.shape,delta)
pyLOM.pprint(0,w.shape,w)
pyLOM.pprint(0,v.shape,v)
pyLOM.pprint(0,'Largest entry of A v - v diag(mu): %e'%np.abs(A@v - v*(delta+1j*w)[None,:]).max())


pyLOM.cr_info()
