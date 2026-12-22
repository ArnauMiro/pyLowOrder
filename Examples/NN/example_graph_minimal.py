#!/usr/bin/env python
#
# Minimal graph example:
#   1) Load DATA/CYLINDER.h5
#   2) Read mesh (group MESH) as pyLOM.Mesh
#   3) Build Graph from mesh
#   4) Print basic graph stats
#   5) Save the mesh and the graph as CYLINDER_GRAPH.h5 in the output folder
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import pyLOM, pyLOM.NN

device = pyLOM.NN.select_device("cpu") # Force CPU for this example, if left in blank it will automatically select the device


## Parameters
DATAFILE  = os.path.join('DATA','CYLINDER.h5') # set the path to CYLINDER.h5
OUTDIR    = 'out'
GRAPHFILE = os.path.join(OUTDIR,'CYLINDER_GRAPH.h5')
pyLOM.NN.create_results_folder(OUTDIR)

# Load mesh
mesh = pyLOM.Mesh.load(DATAFILE)

# Generate graph from mesh
graph = pyLOM.NN.Graph.from_pyLOM_mesh(mesh=mesh,device=device)
graph.validate()

pyLOM.pprint(0,f"Mesh file: {DATAFILE}")
pyLOM.pprint(0,f"Graph nodes: {int(graph.num_nodes)}")
pyLOM.pprint(0,f"Graph edges: {int(graph.num_edges)}")
pyLOM.pprint(0,f"Node features: {list(graph.node_features_dict.keys())}")
pyLOM.pprint(0,f"Edge features: {list(graph.edge_features_dict.keys())}")

mesh.save(GRAPHFILE,mode="w")
graph.save(GRAPHFILE,mode="a")
pyLOM.pprint(0,f"Saved graph: {GRAPHFILE}")

pyLOM.cr_info()
