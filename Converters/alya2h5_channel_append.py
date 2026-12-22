#!/bin/env python
#
# Extract a pyLOM dataset from an Alya case using pyQvarsi
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import os, numpy as np
import pyQvarsi, pyLOM


BASEDIR        = '../'
DSETDIR        = './'
CASESTR        = 'channel'
VARLIST        = ['VELOC','PRESS']
START, DT, END = 500000, 500, 1000000

# In case of restart, load the previous data
listOfInstants = [ii for ii in range(START,END,DT)]
ni = len(listOfInstants)


## Read the Alya mesh with pyQvarsi
mesh = pyQvarsi.MeshAlya.read(CASESTR,basedir=BASEDIR,read_commu=False,read_massm=False)
pyQvarsi.pprint(0,'Run (%d instants)...' % len(listOfInstants),flush=True)


## Create POD dataset
p = pyLOM.PartitionTable.from_pyQvarsi(mesh.partition_table,has_master=True)
m = pyLOM.Mesh.from_pyQvarsi(mesh,ptable=p)
d = pyLOM.Dataset(xyz=m.xyz, ptable=p, order=m.pointOrder, point=True,
	# Add the time as the only variable
	vars  = {'time':{'idim':0,'value':None}}
)
m.save('%s_a.h5'%CASESTR,mode='w',nopartition=True) # This will overwrite any existing file


## Build dataset from the instants
# The instants are stored in blocks of ntime; each block is appended to the file as a new
# part, with the times of its own instants (the parts are joined when the file is loaded)
ntime   = 100
ibuff   = 0
time    = np.zeros((ntime,),np.double)
X_PRESS = np.zeros((mesh.nnod,ntime),dtype=np.double) # POD matrix, VELOC and PRESS
X_VELOX = np.zeros((mesh.nnod,ntime),dtype=np.double) # POD matrix, VELOC and PRESS
X_VELOY = np.zeros((mesh.nnod,ntime),dtype=np.double) # POD matrix, VELOC and PRESS
X_VELOZ = np.zeros((mesh.nnod,ntime),dtype=np.double) # POD matrix, VELOC and PRESS
for ii,instant in enumerate(listOfInstants):
	if ii%100 == 0: pyQvarsi.pprint(1,'Processing instant %d...'%instant,flush=True)
	# Read data
	field, header = pyQvarsi.FieldAlya.read(CASESTR,VARLIST,instant,mesh.xyz,basedir=BASEDIR)
	# Store time
	time[ibuff] = header.time
	# Store the POD matrix
	X_PRESS[:,ibuff] = field['PRESS']
	X_VELOX[:,ibuff] = field['VELOC'][:,0]
	X_VELOY[:,ibuff] = field['VELOC'][:,1]
	X_VELOZ[:,ibuff] = field['VELOC'][:,2]
	ibuff += 1
	# Append the block when it is full or at the last instant (the last block can be shorter)
	if ibuff == ntime or ii == ni-1:
		pyQvarsi.pprint(1,'Printing instant %d...'%instant,flush=True)
		d.set_variable('time',time[:ibuff].copy())
		d.add_field('PRESS',1,np.ascontiguousarray(X_PRESS[:,:ibuff]))
		d.add_field('VELOX',1,np.ascontiguousarray(X_VELOX[:,:ibuff]))
		d.add_field('VELOY',1,np.ascontiguousarray(X_VELOY[:,:ibuff]))
		d.add_field('VELOZ',1,np.ascontiguousarray(X_VELOZ[:,:ibuff]))
		d.save('%s_a.h5'%CASESTR,append=True,nopartition=True) # Further saves are already on append mode
		# Reset counters
		ibuff  = 0


pyQvarsi.cr_info()
pyLOM.cr_info()