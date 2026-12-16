#!/usr/bin/env python
#
# Example of the mesh utilities: geometrical quantities of the
# cylinder mesh, stored in a dataset and written for ParaView.
#
# Last revision: 16/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM


## Parameters
DATAFILE = os.path.join('DATA','CYLINDER.h5') # set the path to CYLINDER.h5
OUTDIR   = 'out'


## Load cylinder mesh
m = pyLOM.Mesh.load(DATAFILE)
pyLOM.pprint(0,m)


## Compute geometrical information (this may take a while depending on your mesh size)
xyz_center = m.xyzc              # Cell centers
surf_norms = m.normal            # Cell normals, with the area of the cell as length
edge_norms = m.wall_normal       # Unit normals of the edges of each cell
cell_conec = m.cell_connectivity # Neighbours of each cell, padded with -1

# Ensure that the normals are coherent
edge_dict  = pyLOM.math.edge_to_cells(cell_conec)
surf_norms = pyLOM.math.fix_normals_coherence(surf_norms,edge_dict,cell_conec,m.ncells)

pyLOM.pprint(0,'surf_norms:',surf_norms.shape)
pyLOM.pprint(0,'edge_norms:',edge_norms.shape)
pyLOM.pprint(0,'cell_connectivity:',cell_conec.shape)


## Store them in a dataset on the cells
d = pyLOM.Dataset(xyz=xyz_center,ptable=m.partition_table,order=m.cellOrder,point=False,
	# Add the time as the only variable
	vars  = {'time':{'idim':0,'value':np.array([0])}},
	# Now add all the arrays to be stored in the dataset: one row per cell and
	# component (the components of a cell are consecutive) and one column per instant
	SURF_NORMS  = {'ndim':surf_norms.shape[1],'value':surf_norms.reshape(-1,1)},
	EDGE_NORM_1 = {'ndim': 3,'value':edge_norms[:,:3].reshape(-1,1)},
	EDGE_NORM_2 = {'ndim': 3,'value':edge_norms[:,3:6].reshape(-1,1)},
	EDGE_NORM_3 = {'ndim': 3,'value':edge_norms[:,6:9].reshape(-1,1)},
	EDGE_NORM_4 = {'ndim': 3,'value':edge_norms[:,9:12].reshape(-1,1)},
	CELL_CONEC  = {'ndim': 4,'value':cell_conec.reshape(-1,1)},
)
pyLOM.pprint(0,'Dataset created with the following variables:')
pyLOM.pprint(0,d)

# Save the dataset (mode='w' overwrites the results of a previous run) and load it back to verify
os.makedirs(OUTDIR,exist_ok=True)
d.save(os.path.join(OUTDIR,'example_mesh.h5'),mode='w')
d_load = pyLOM.Dataset.load(os.path.join(OUTDIR,'example_mesh.h5'),ptable=m.partition_table)
pyLOM.pprint(0,'Dataset loaded back:')
pyLOM.pprint(0,d_load)


## Dump to ParaView
pyLOM.io.pv_writer(m,d,'mesh',basedir=os.path.join(OUTDIR,'mesh'),instants=[0],times=[0.],vars=['SURF_NORMS','EDGE_NORM_1','EDGE_NORM_2','EDGE_NORM_3','EDGE_NORM_4','CELL_CONEC'],fmt='vtkh5')


## Print timings
pyLOM.cr_info()
