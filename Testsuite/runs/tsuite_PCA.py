#!/usr/bin/env python
#
# PYLOM Testsuite POD
#
# Last revision: 20/09/2024
from __future__ import print_function, division

import sys, os, json, numpy as np
import pyLOM


## Parameters
DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
PARAMS    = json.loads(str(sys.argv[4]).replace("'",'"').lower())
DTYPE     = np.dtype(PARAMS.get('dtype','float64')) # precision of the data and of every input

## Data loading
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X = d.X(*VARIABLES,dtype=DTYPE)

## Run POD
comp,scores = pyLOM.PCA.run(X,**PARAMS['run']) # PSI are POD modes

## Testsuite output
pyLOM.pprint(0,'TSUITE components  =',comp.min(),comp.max(),comp.mean())
# The mean of the scores is zero up to roundoff, so the mean of their absolute value is printed
pyLOM.pprint(0,'TSUITE scores      =',scores.min(),scores.max(),np.abs(scores).mean())
pyLOM.pprint(0,'TSUITE bits        =',*[np.finfo(a.dtype).bits for a in (comp,scores)])

## Show and print timings
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')