#!/usr/bin/env python
#
# Example of several statistical metrics compared with numpy,
# with the data distributed over the ranks.
#
# Last revision: 17/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Reference metrics over all the entries, as pyLOM computes them
def rmse(y_true,y_pred): return np.sqrt(np.mean((y_true-y_pred)**2))
def mae(y_true,y_pred):  return np.mean(np.abs(y_true-y_pred))
def r2(y_true,y_pred):   return 1. - np.sum((y_true-y_pred)**2)/np.sum((y_true-np.mean(y_true))**2)

def compare(y_true,y_pred):
	# Each rank holds some rows; pyLOM adds up the ranks, numpy uses all the rows
	istart, iend = pyLOM.utils.worksplit(0,y_true.shape[0],pyLOM.utils.MPI_RANK,nWorkers=pyLOM.utils.MPI_SIZE)
	yt = np.ascontiguousarray(y_true[istart:iend])
	yp = np.ascontiguousarray(y_pred[istart:iend])
	pyLOM.pprint(0,'pyLOM RMSE: ',pyLOM.math.RMSE(yt,yp,relative=False),flush=True)
	pyLOM.pprint(0,'pyLOM MAE:  ',pyLOM.math.MAE(yt,yp),flush=True)
	pyLOM.pprint(0,'pyLOM r2:   ',pyLOM.math.r2(yt,yp),flush=True)
	pyLOM.pprint(0,'numpy RMSE: ',rmse(y_true,y_pred),flush=True)
	pyLOM.pprint(0,'numpy MAE:  ',mae(y_true,y_pred),flush=True)
	pyLOM.pprint(0,'numpy r2:   ',r2(y_true,y_pred),flush=True)


## Vector fields
pyLOM.pprint(0,'Vector field:',flush=True)
y_true = np.array([3, -0.5, 2, 7],np.double)
y_pred = np.array([2.5, 0.0, 2, 8],np.double)
compare(y_true,y_pred)


## Matrix fields
pyLOM.pprint(0,'Matrix field:',flush=True)
y_true = np.array([[0.5, 1],[-1, 1],[7, -6]],np.double)
y_pred = np.array([[0, 2],[-1, 2],[8, -5]],np.double)
compare(y_true,y_pred)


pyLOM.cr_info()
