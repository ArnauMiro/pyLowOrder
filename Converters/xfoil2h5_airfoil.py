#!/usr/bin/env python
#
# Conversor of TXT file to HDF5 file.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Parameters
TXTFILE = os.path.join('DATA','dataset_xfoil.txt')
OUTFILE = os.path.join('DATA','AIRFOIL.h5')


## Read dataset
data = np.loadtxt(
    TXTFILE,
    usecols=range(0,5),
    delimiter="\t",
    comments="#",
    dtype=np.float32,
    skiprows=1
)
pyLOM.pprint(0,data.shape)

# Obtain unique Reynolds and AoA
Re_u  = np.unique(data[:, 0])
AoA_u = np.unique(data[:, 1])
pyLOM.pprint(0,'Reynolds (unique):', len(Re_u), Re_u)
pyLOM.pprint(0,'AoA (unique):', len(AoA_u), AoA_u)

# Obtain Reynolds and AoA
AoA, Re = [], []
for RR in Re_u:
    # Find a subdataset for the given Re
    d1 = data[data[:,0] == RR]
    for AA in AoA_u:
        # Find a subdataset for the given AoA
        d2 = d1[d1[:,1] == AA]
        if len(d2) > 0:
            Re.append(RR)
            AoA.append(AA)
Re, AoA  = np.array(Re), np.array(AoA)
pyLOM.pprint(0,'Reynolds:', len(Re))
pyLOM.pprint(0,'AoA:', len(AoA))

# Obtain the number of points on the airfoil
npoints = 99 # number of points in the airfoil
xy = data[:npoints,2:4]
pyLOM.pprint(0,'xy: ',xy.shape)

# Obtain the CP
cp = np.ascontiguousarray(data[:,4:5].reshape((npoints,len(AoA)),order='F'))
pyLOM.pprint(0,'cp: ',cp.shape)

# Create a serial partition table
ptable = pyLOM.PartitionTable.new(1,npoints,npoints)
pyLOM.pprint(0,ptable)

# Create a pyLOM dataset
d = pyLOM.Dataset(xyz=xy, ptable=ptable, order=np.arange(xy.shape[0]), point=True,
    # Add the variables
    vars  = {
        'Re'  : {'idim':0,'value':Re},
        'AoA' : {'idim':0,'value':AoA},
    },
    # Now add all the arrays to be stored in the dataset
    # It is important to convert them as C contiguous arrays
    cp      = {'ndim':1,'value':cp},
)
pyLOM.pprint(0,d)
d.save(OUTFILE,mode='w') # Store dataset, overwrite

pyLOM.cr_info()
