#!/usr/bin/env python
#
# Example of the Vandermonde matrices of some eigenvalues.
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Eigenvalues, as their real and imaginary parts
real = np.array([5., 8., 9., 12.])
imag = np.array([4., 1., 7., -5.])
mu   = real + 1j*imag


## Powers 0 to ncols-1
ncols = 3
Vand  = pyLOM.math.vandermonde(real, imag, real.shape[0], ncols)
pyLOM.pprint(0,'Vandermonde matrix: \n', Vand)
pyLOM.pprint(0,'Largest relative difference with NumPy: %e'%(np.abs(Vand - mu[:,None]**np.arange(ncols)[None,:]).max()/np.abs(Vand).max()))


## Powers at some instants, in time steps
time = np.arange(0, 5, dtype = np.double)
Vand = pyLOM.math.vandermondeTime(real, imag, real.shape[0], time)
pyLOM.pprint(0,'Vandermonde matrix: \n', Vand)
pyLOM.pprint(0,'Largest relative difference with NumPy: %e'%(np.abs(Vand - mu[:,None]**time[None,:]).max()/np.abs(Vand).max()))


pyLOM.cr_info()
