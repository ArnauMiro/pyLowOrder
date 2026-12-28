#!/usr/bin/env python
#
# PYLOM Testsuite: in-place TSQR
#
# pyLOM.math.tsqr_inplace against pyLOM.math.tsqr on the same data. With one block
# of rows per rank (the default for this data) Q and R must be bitwise those of
# tsqr; with several blocks (block_rows) they must agree to rounding. Q must be
# written over the input array. The rounding errors depend on the CPU and on the
# libraries, so they are compared with a limit in units of the machine precision and
# only the outcome goes to the reference. With "master", rank 0 holds no rows, as in Alya;
# with "gavi", the QR methods of pyLOM.NN.GAVI.QR are checked as well. Every
# printed value is global (the same on every rank), so the output does not depend
# on the number of ranks.
#
# Last revision: 28/12/2026
from __future__ import print_function, division

import sys, os, json, numpy as np
import pyLOM
from pyLOM.utils import mpi_reduce


## Parameters
DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
PARAMS    = json.loads(str(sys.argv[4]).replace("'",'"').lower())
DTYPE     = np.dtype(PARAMS.get('dtype','float64')) # precision of the data and of every input
BLOCKS    = int(PARAMS.get('block_rows',5000))      # rows of a block for the run with several blocks


## Data loading (with "master", rank 0 holds no rows and the data goes to ranks 1 to MPI_SIZE-1)
if PARAMS.get('master',False):
	pt0    = pyLOM.io.h5_load_partition_table(DATAFILE)
	ptable = pyLOM.PartitionTable.new(max(pyLOM.utils.MPI_SIZE-1,1),int(np.sum(pt0.Elements)),int(np.sum(pt0.Points)),has_master=True)
	d      = pyLOM.Dataset.load(DATAFILE,ptable=ptable)
else:
	m = pyLOM.Mesh.load(DATAFILE)
	d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
X = np.ascontiguousarray(d.X(*VARIABLES,dtype=DTYPE))
os.makedirs(OUTDIR,exist_ok=True)

gmax  = lambda a: mpi_reduce(float(np.abs(a).max()) if a.size > 0 else 0.,op='max',all=True)
gmin  = lambda a: mpi_reduce(float(a.min()) if a.size > 0 else np.inf,op='min',all=True)
gmean = lambda a: mpi_reduce(float(a.sum()),op='sum',all=True)/max(mpi_reduce(a.size,op='sum',all=True),1)
gall  = lambda b: mpi_reduce(int(b),op='min',all=True)


## Reference: tsqr
Q0, R0 = pyLOM.math.tsqr(X.copy())


## In-place TSQR with the default blocks (one block per rank for this data)
A      = X.copy()
Q1, R1 = pyLOM.math.tsqr_inplace(A)
nb1    = mpi_reduce(pyLOM.math.tsqr_inplace_blocks(A.shape[0],A.shape[1],A.dtype.itemsize).shape[0]-1,op='max',all=True)
pyLOM.pprint(0,'TSUITE inplace       =',gall(Q1 is A),gall(A.size == 0 or np.shares_memory(Q1,A)))
pyLOM.pprint(0,'TSUITE bitwise       =',nb1,gall(np.array_equal(Q0,Q1)),int(np.array_equal(R0,R1)))


## In-place TSQR with several blocks of rows: same Q and R to rounding
A      = X.copy()
Q2, R2 = pyLOM.math.tsqr_inplace(A,block_rows=BLOCKS)
nb2    = mpi_reduce(pyLOM.math.tsqr_inplace_blocks(A.shape[0],A.shape[1],A.dtype.itemsize,BLOCKS).shape[0]-1,op='max',all=True)
I2     = pyLOM.math.matmulp(pyLOM.math.transpose(Q2),Q2)
orth   = float(np.abs(I2 - np.eye(I2.shape[0],dtype=I2.dtype)).max())
recon0 = gmax(pyLOM.math.matmul(Q0,R0) - X)/gmax(X)
recon2 = gmax(pyLOM.math.matmul(Q2,R2) - X)/gmax(X)
# Column j of Q is determined to about eps |R_00|/|R_jj| in any QR (tsqr included), so the
# difference of Q is compared after scaling column j by |R_jj|/|R_00|
dR     = np.abs(np.diag(R0)).astype(np.float64)
dQs    = gmax((Q2-Q0)*(dR/dR[0])[None,:].astype(Q0.dtype))
pyLOM.pprint(0,'TSUITE blocks        =',int(nb2 > 1),gall(Q2 is A))
# Each error must be below its limit, about ten times the largest value seen over several CPUs,
# numbers of ranks and both precisions (40, 9, 6, 1228 and 294 times the machine precision)
errs   = np.array([dQs,float(np.abs(R2-R0).max()/np.abs(R0).max()),orth,recon0,recon2])/np.finfo(DTYPE).eps
limits = [500,100,100,10000,3000]
pyLOM.pprint(0,'Errors / machine precision: Q, R, orthogonality, tsqr, tsqr_inplace:',*['%.1f (limit %d)' % (e,l) for e,l in zip(errs,limits)])
pyLOM.pprint(0,'TSUITE blocks_ok     =',*[int(e < l) for e,l in zip(errs,limits)])
pyLOM.pprint(0,'TSUITE R             =',float(R2.min()),float(R2.max()),float(R2.mean()))
# Q of the well determined columns, |R_jj| >= 1e-2 |R_00|
good   = dR >= 1e-2*dR[0]
Qg     = np.ascontiguousarray(Q2[:,good])
pyLOM.pprint(0,'TSUITE Q             =',int(good.sum()),gmin(Qg),-gmin(-Qg),gmean(Qg))
pyLOM.pprint(0,'TSUITE bits          =',*[np.finfo(a.dtype).bits for a in (Q1,R1,Q2,R2)])


## Exact QR methods of GAVI (fluctuations: the temporal mean is removed)
if PARAMS.get('gavi',False):
	import pyLOM.NN
	k       = X.shape[1]
	Qt, Bt  = pyLOM.NN.GAVI.QR(X,k,method='tsqr')
	Qi, Bi  = pyLOM.NN.GAVI.QR(X,k,method='tsqr_inplace')
	Xf      = X - pyLOM.math.temporal_mean(X)[:,None]
	Qk, Bk  = pyLOM.NN.GAVI.QR(X,k//2,method='tsqr_inplace')
	pyLOM.pprint(0,'TSUITE gavi_qr       =',gall(np.array_equal(Qt,Qi)),int(np.array_equal(Bt,Bi)),gmax(pyLOM.math.matmul(Qi,Bi)-Xf)/gmax(Xf),Qk.shape[1],Bk.shape[0],Bk.shape[1])
	pyLOM.pprint(0,'TSUITE gavi_qr_trunc =',gmax(Qk-Qi[:,:k//2]),float(np.abs(Bk-Bi[:k//2]).max()))
	pyLOM.pprint(0,'TSUITE gavi_input    =',gall(np.array_equal(X,d.X(*VARIABLES,dtype=DTYPE)))) # GAVI.QR leaves the data as it was


pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
