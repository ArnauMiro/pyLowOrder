#!/usr/bin/env python
#
# PYLOM Testsuite
# Run GNS on the cylinder testsuite dataset
#
# Last revision: 03/04/2026
from __future__ import print_function, division

import sys, os
import pyLOM, pyLOM.NN

from pyLOM import Mesh
from pyLOM.NN import Graph
from pyLOM.NN.utils.config_schema import GNSModelConfig, GNSTrainingConfig
from pyLOM.NN import dataclass_from_dict


DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
SEED      = 42
pyLOM.NN.set_seed(SEED) # deterministic training (shuffled loaders too), so the testsuite can check the outputs


## Data loading
d = pyLOM.Dataset.load(DATAFILE)
y = d.X(*VARIABLES)


## Set device
device = pyLOM.NN.select_device("cpu")


## Load pyLOM dataset and set up results output
RESUDIR = os.path.join(OUTDIR, f"GNS_{os.path.splitext(os.path.basename(DATAFILE))[0]}")
pyLOM.NN.create_results_folder(RESUDIR, verbose=False)


## Build the graph and save it in the results folder (never in the data file)
mesh       = pyLOM.Mesh.load(DATAFILE,mpio=False)
mesh_shape = (int(mesh.ncells),)
graph      = pyLOM.NN.Graph.from_pyLOM_mesh(mesh=mesh,device=device)
GRAPHFILE  = os.path.join(RESUDIR,"graph.h5")
graph.save(GRAPHFILE,mode="w")


## Generate torch dataset
input_scaler  = pyLOM.NN.MinMaxScaler()
output_scaler = pyLOM.NN.MinMaxScaler()

nn_dataset = pyLOM.NN.Dataset.load(
    DATAFILE,
    field_names=VARIABLES,
    variables_names=["time"],
    add_variables=True,
    add_mesh_coordinates=False,
    mesh_shape=mesh_shape,
    inputs_scaler=input_scaler,
    outputs_scaler=output_scaler,
    squeeze_last_dim=False,
    channels_last=True,
)

td_train, td_test = nn_dataset.get_splits([0.8, 0.2])


## Generate model
model_cfg = GNSModelConfig(
    input_dim=1,
    output_dim=1,
    latent_dim=16,
    hidden_size=16, # small and short training: the testsuite checks that it runs and is deterministic, not its accuracy
    num_msg_passing_layers=1,
    encoder_hidden_layers=2,
    decoder_hidden_layers=1,
    message_hidden_layers=1,
    update_hidden_layers=1,
    groupnorm_groups=1,
    activation="torch.nn.ELU",
    p_dropout=0.0,
    seed=SEED,
    device="cpu",
    debug=False,
)

train_cfg_dict = {
    "epochs": 1,
    "lr": 1.0e-3,
    "weight_decay": 0.0,
    "lr_gamma": 0.98,
    "lr_scheduler_step": 1,
    "loss_fn": "torch.nn.MSELoss",
    "optimizer": "torch.optim.Adam",
    "scheduler": "torch.optim.lr_scheduler.StepLR",
    "print_every": 1,
    "dataloader": {
        "batch_size": 4,
        "shuffle": True,
        "num_workers": 0,
        "pin_memory": False,
    },
    "subgraph_loader": {
        "batch_size": 2048,
        "shuffle": True,
        "input_nodes": None,
        "mode": "nodes",
        "seed_selector": {"type": "all", "frac": None, "nodes_path": None},
    },
}

train_cfg = dataclass_from_dict(GNSTrainingConfig, train_cfg_dict, strict=True)

model = pyLOM.NN.GNS.from_graph_path(config=model_cfg, graph_path=GRAPHFILE)

pipeline = pyLOM.NN.Pipeline(
    train_dataset=td_train,
    test_dataset=td_test,
    model=model,
    training_params={"config": train_cfg},
)

training_logs = pipeline.run()


## check saving and loading the model
pipeline.model.save(os.path.join(RESUDIR, "model.pth"))
model = pyLOM.NN.GNS.load(os.path.join(RESUDIR, "model.pth"))
preds = model.predict(td_test)

scaled_preds = output_scaler.inverse_transform([preds])[0]
scaled_y     = output_scaler.inverse_transform([td_test[:][1].numpy()])[0]


## Testsuite output
pyLOM.pprint(0, "TSUITE y            =", y.min(), y.max(), y.mean())
pyLOM.pprint(0, "TSUITE scaled_y     =", scaled_y.min(), scaled_y.max(), scaled_y.mean())
pyLOM.pprint(0, "TSUITE scaled_preds =", scaled_preds.min(), scaled_preds.max(), scaled_preds.mean())

pyLOM.cr_info()
pyLOM.pprint(0, "End of output")
