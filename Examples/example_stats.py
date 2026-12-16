#!/usr/bin/env python
#
# Example of several statistical metrics
# compared with numpy
#
# Last revision: 15/12/2026
from __future__ import print_function, division

import numpy as np
import pyLOM


## Reference metrics over all the entries, as pyLOM computes them
def rmse(y_true,y_pred): return np.sqrt(np.mean((y_true-y_pred)**2))
def mae(y_true,y_pred):  return np.mean(np.abs(y_true-y_pred))
def r2(y_true,y_pred):   return 1. - np.sum((y_true-y_pred)**2)/np.sum((y_true-np.mean(y_true))**2)


## Vectorial fields 
pyLOM.pprint(0,'Vectorial field:')
y_true = np.array([3, -0.5, 2, 7],np.double)
y_pred = np.array([2.5, 0.0, 2, 8],np.double)

pyLOM.pprint(0,'pyLOM RMSE: ', pyLOM.math.RMSE(y_true,y_pred,relative=False))
pyLOM.pprint(0,'pyLOM MAE:  ', pyLOM.math.MAE(y_true,y_pred))
pyLOM.pprint(0,'pyLOM r2:   ', pyLOM.math.r2(y_true,y_pred))
pyLOM.pprint(0,'numpy RMSE: ', rmse(y_true,y_pred))
pyLOM.pprint(0,'numpy MAE:  ', mae(y_true,y_pred))
pyLOM.pprint(0,'numpy r2:   ', r2(y_true,y_pred))


## Matricial fields
pyLOM.pprint(0,'Matricial field:')
y_true =  np.array([[0.5, 1],[-1, 1],[7, -6]],np.double)
y_pred =  np.array([[0, 2],[-1, 2],[8, -5]],np.double)

pyLOM.pprint(0,'pyLOM RMSE: ', pyLOM.math.RMSE(y_true,y_pred,relative=False))
pyLOM.pprint(0,'pyLOM MAE:  ', pyLOM.math.MAE(y_true,y_pred))
pyLOM.pprint(0,'pyLOM r2:   ', pyLOM.math.r2(y_true,y_pred))
pyLOM.pprint(0,'numpy RMSE: ', rmse(y_true,y_pred))
pyLOM.pprint(0,'numpy MAE:  ', mae(y_true,y_pred))
pyLOM.pprint(0,'numpy r2:   ', r2(y_true,y_pred))

pyLOM.cr_info()
