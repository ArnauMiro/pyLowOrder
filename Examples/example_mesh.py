#!/usr/bin/env python
#
# Example to showcase mesh utilities.
#
# Last revision: 01/02/2023
from __future__ import print_function, division

import os
import numpy as np
import pyLOM


## Load cylinder mesh
DATAFILE = os.path.join('DATA','CYLINDER.h5') # set the path to CYLINDER.h5

m = pyLOM.Mesh.load(DATAFILE)
pyLOM.pprint(0,m)


## Compute geometrical information (this may take a while depending on your mesh size)
xyz_center = m.xyzc # Cell nodes
surf_norms = m.normal
edge_norms = m.wall_normal
cell_conec = m.cell_connectivity

# Ensure that the normals are coherent
edge_dict = pyLOM.vmmath.edge_to_cells(cell_conec)
surf_norms = pyLOM.vmmath.fix_normals_coherence(surf_norms, edge_dict, cell_conec, m.ncells)

# Create a dummy variable to test saving
dummy_var = np.zeros((2*m.ncells,3),np.double)

pyLOM.pprint(0,"surf_norms: ", surf_norms.shape)
pyLOM.pprint(0,"edge_norms: ", edge_norms.shape)
pyLOM.pprint(0,"cell_connectivity: ", cell_conec.shape)

## Export to ParaView for visualization
d = pyLOM.Dataset(xyz=xyz_center, ptable=m.partition_table, order=m.cellOrder, point=False,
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
pyLOM.pprint(0, "SURF_NORMS:", surf_norms.shape, "->", surf_norms.flatten().shape)
pyLOM.pprint(0, "ptable:", m.partition_table, "cells:", m.ncells)

pyLOM.pprint(0, "Dataset created with the following variables:")
pyLOM.pprint(0,d)
d.save('./example_mesh.h5',mode='w')
pyLOM.pprint(0, "Dataset saved to ./example_mesh.h5")

pyLOM.pprint(0, "Loading the dataset back to verify")
d_load = pyLOM.Dataset.load('./example_mesh.h5')
pyLOM.pprint(0, d_load)
pyLOM.io.pv_writer(m,d,'mesh',basedir='./',instants=[0],times=[0.],vars=['SURF_NORMS','EDGE_NORM_1', 'EDGE_NORM_2', 'EDGE_NORM_3', 'EDGE_NORM_4','CELL_CONEC'],fmt='vtkh5')
pyLOM.pprint(0, "Mesh saved to ./mesh.vtkh5")
pyLOM.cr_info()