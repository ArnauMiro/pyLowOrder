#!/usr/bin/env python
#
# Extract a pyLOM dataset from a SOD2D case using pyQvarsi
#
# Last revision: 16/12/2026
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyQvarsi, pyLOM


BASEDIR        = '../sod2d_gitlab/'
CASESTR        = 'cube'
VARLIST        = ['u_x']
START, DT, END = 1, 200, 2001

listOfInstants = [ii for ii in range(START,END,DT)]
ni = len(listOfInstants)


## Read the SOD2D mesh with pyQvarsi
mesh = pyQvarsi.MeshSOD2D.read(CASESTR,basedir=BASEDIR)
pyQvarsi.pprint(0,'Run (%d instants)...' % ni,flush=True)


## Create the pyLOM mesh and partition table
# SOD2D has no master rank, and its high order elements become
# porder**ndime linear cells (VTK connectivity, sod=True)
p = pyLOM.PartitionTable.from_pyQvarsi(mesh.partition_table,porder=mesh.porder,has_master=False)
m = pyLOM.Mesh.from_pyQvarsi(mesh,ptable=p,sod=True)


## Build dataset from the instants
time    = np.zeros((ni,),np.double)
X_VELOX = np.zeros((mesh.nnod,ni),dtype=np.double)
for ii,instant in enumerate(listOfInstants):
	if ii%100 == 0: pyQvarsi.pprint(0,'Processing instant %d...'%instant,flush=True)
	# Read data (SOD2D fields carry their time)
	field = pyQvarsi.FieldSOD2D.read(CASESTR,VARLIST,instant,mesh.xyz,basedir=BASEDIR)
	# Store time
	time[ii] = field.time
	# Store the POD matrix
	X_VELOX[:,ii] = field['u_x']


## Create dataset for pyLOM
d = pyLOM.Dataset(xyz=m.xyz, ptable=p, order=m.pointOrder, point=True,
	# Add the time as the only variable
	vars  = {'time':{'idim':0,'value':time}},
	# Now add all the arrays to be stored in the dataset
	VELOX = {'ndim':1,'value':X_VELOX},
)


## Store dataset
# Nopartition will eliminate the partition of SOD2D and allow the dataset to be run
# with any number of processors but will increase the save time to the disk
# Use with great care!!
m.save('%s.h5'%CASESTR,nopartition=True,mode='w') # This will overwrite any existing file
d.save('%s.h5'%CASESTR,nopartition=True) # This is already on append mode


pyQvarsi.cr_info()
pyLOM.cr_info()
