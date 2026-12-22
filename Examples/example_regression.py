#!/usr/bin/env python
#
# Example of the least squares and ridge regressions.
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Fit a line y = m x + c to some points
x = np.ascontiguousarray(np.array([0, 1, 2, 3],np.double))
y = np.ascontiguousarray(np.array([-1, 0.2, 0.9, 2.1],np.double))
A = np.ascontiguousarray(np.vstack([x, np.ones(len(x),np.double)]).T)


## Least squares and ridge regression
m,c = pyLOM.math.least_squares(A,y)
pyLOM.pprint(0,'pyLOM LSTSQ:',m,c)

m,c = pyLOM.math.ridge_regression(A,y,0.01)
pyLOM.pprint(0,'pyLOM RIDGE:',m,c)


## NumPy
m,c = np.linalg.lstsq(A, y, rcond=None)[0]
pyLOM.pprint(0,'numpy LSTSQ:',m,c)


pyLOM.cr_info()
