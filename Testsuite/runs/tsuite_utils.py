#!/usr/bin/env python
#
# PYLOM Testsuite: utils
#
# MPI routines, timers (cr) and memory channels (mem) of pyLOM.utils on small synthetic
# data. Every output is 1 where the result is the expected one on all the ranks, so it
# depends neither on the machine nor on the number of ranks.
#
# Several of the errors checked here used to leave the ranks waiting forever, so an error
# on one rank aborts the run and an alarm ends it if it hangs.
#
# Last revision: 28/12/2026
from __future__ import print_function, division

import sys, io, signal, contextlib, importlib, traceback, numpy as np
import pyLOM
from pyLOM.utils import MPI_COMM, MPI_RANK, MPI_SIZE, mpi_reduce, mpi_scatter, mpi_gather, worksplit, writesplit

# The names cr and mem of pyLOM.utils are the decorators
CR  = importlib.import_module('pyLOM.utils.cr')
MEM = importlib.import_module('pyLOM.utils.mem')

TIMEOUT = 120 # seconds
if hasattr(signal,'alarm'): signal.alarm(TIMEOUT)

def abort(*error):
	'''Print an uncaught error and end all the ranks'''
	traceback.print_exception(*error)
	sys.stderr.flush()
	MPI_COMM.Abort(1)
sys.excepthook = abort

def check(name,*values):
	'''Print 1 for each value that is true on all the ranks'''
	pyLOM.pprint(0,'TSUITE %-13s ='%name,*[int(all(MPI_COMM.allgather(bool(v)))) for v in values])

def same(a,b):
	'''Same shape and values, with NaN equal to NaN'''
	return np.shape(a) == np.shape(b) and np.array_equal(a,b,equal_nan=True)

def printed(func,*args,**kwargs):
	'''Lines that a function prints on this rank'''
	out = io.StringIO()
	with contextlib.redirect_stdout(out): func(*args,**kwargs)
	return [line for line in out.getvalue().split('\n') if line.strip()]


## Reductions: every rank builds the values of all the ranks, so the result is known
V    = np.array([[r,-r,(r*7)%5] for r in range(MPI_SIZE)],dtype=np.double) # one row per rank
Vnan = V.copy()
Vnan[-1,0], Vnan[:,2] = np.nan, np.nan # NaN on one rank only, and on all of them
v, vnan = V[MPI_RANK], Vnan[MPI_RANK]
finite  = Vnan[:-1,0] if MPI_SIZE > 1 else np.array([np.nan])
check('reduce_array',*[same(mpi_reduce(v,op=op,all=True),f(V,axis=0)) for op,f in (('sum',np.sum),('max',np.max),('min',np.min))])
check('reduce_scalar',*[mpi_reduce(MPI_RANK,op=op,all=True) == f(range(MPI_SIZE)) for op,f in (('sum',sum),('max',max),('min',min))])
check('reduce_nan',*[same(mpi_reduce(vnan,op=op,all=True),f(Vnan,axis=0)) for op,f in (('max',np.max),('min',np.min))])
check('reduce_nanfun',*[same(mpi_reduce(vnan,op=op,all=True),[f(finite),f(V[:,1]),np.nan]) for op,f in (('nansum',np.sum),('nanmax',np.max),('nanmin',np.min))])
check('reduce_arg',*[tuple(mpi_reduce((float(v[2]),MPI_RANK),op=op,all=True)) == (f(V[:,2]),i(V[:,2])) for op,f,i in (('argmax',np.max,np.argmax),('argmin',np.min,np.argmin))])
root = MPI_SIZE-1 # the other ranks keep their own values
check('reduce_root',same(mpi_reduce(v,op='max',root=root),V.max(axis=0) if MPI_RANK == root else v))


## Split and scatter: one to three dimensions, also with fewer rows than ranks
ok = []
for shape in ((11,),(11,3),(11,3,2),(2,),(2,3)):
	A      = np.arange(np.prod(shape)).reshape(shape)
	i0, i1 = worksplit(0,shape[0],MPI_RANK)
	Ai     = mpi_scatter(A if MPI_RANK == 0 else None,do_split=True)
	ok.append(same(Ai,A[i0:i1]) and same(mpi_gather(Ai,all=True),A))
check('scatter',*ok)
ok = []
for start,end in ((0,11),(5,16),(5,7),(3,3)):
	bounds = [worksplit(start,end,r) for r in range(MPI_SIZE)]
	items  = [i for b in bounds for i in range(*b)]
	ok.append(items == list(range(start,end)))
check('worksplit',*ok)
ok = []
for master in (True,False):
	n      = MPI_RANK + 2
	counts = np.arange(MPI_SIZE) + 2
	if not master: counts[0] = 0
	first  = int(counts[:MPI_RANK].sum())
	ok.append(tuple(writesplit(n,master)) == (first,first+counts[MPI_RANK]))
check('writesplit',*ok)


## Timers (cr) and memory channels (mem): the same checks for both
def fails(decorator):
	'''Whether a decorated function that fails can be called again'''
	@decorator('fails')
	def func(): raise ValueError('expected')
	for _ in range(2):
		try: func()
		except ValueError: pass
	return True

for name,mod,start,stop,info,reset,decorator in (
	('cr' ,CR ,CR.cr_start  ,CR.cr_stop  ,CR.cr_info  ,CR.cr_reset  ,CR.cr  ),
	('mem',MEM,MEM.mem_start,MEM.mem_stop,MEM.mem_info,MEM.mem_reset,MEM.mem)):
	reset()
	empty = len(mod.CHANNEL_DICT) == 0
	for _ in range(3): start('chan',0); stop('chan',0)
	ncall = mod.CHANNEL_DICT['chan'].nop == 3
	# Of one rank: only that rank prints. Of all of them: rank 0 prints the channels combined
	one   = [printed(info,rank=r) for r in (0,MPI_SIZE-1)]
	allr  = printed(info)
	check(name+'_info',*[len(l) == (2 if MPI_RANK == r else 0) for l,r in zip(one,(0,MPI_SIZE-1))],
		len(allr) == (2 if MPI_RANK == 0 else 0),MPI_RANK > 0 or ' %d '%(3*MPI_SIZE) in allr[1])
	# With a channel in its first call, whose average is 0
	start('first',0)
	run   = printed(info)
	check(name+'_running',len(run) == (3 if MPI_RANK == 0 else 0),(mod.CHANNEL_DICT['first'].tavg if name == 'cr' else mod.CHANNEL_DICT['first'].mavg) == 0)
	stop('first',0)
	check(name+'_state',empty,ncall,fails(decorator) and mod.CHANNEL_DICT['fails'].nop == 2)
	reset()


## Memory of this process (Linux only), checked with an array of known size
MB = 50
MEM.mem_start('array',0)
x  = np.ones((MB*1000000//8,),np.double)
MEM.mem_stop('array',0)
used  = MEM.CHANNEL_DICT['array'].msum*1024/1e6
linux = sys.platform.startswith('linux')
pyLOM.pprint(0,'Array of %d MB measured as %.1f MB'%(MB,used))
check('mem_array',not linux or abs(used-MB) < 0.1*MB)
MEM.mem_reset()


if hasattr(signal,'alarm'): signal.alarm(0)
pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
