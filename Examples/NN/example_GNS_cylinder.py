#!/usr/bin/env python
#
# Example of GNS for a cylinder dataset, with the config-driven GNS interface.
#
# The configuration is in configs/example_GNS_cylinder_config.yaml:
#   - datasets: the data file, and the fractions and the seed of the random split
#     of its snapshots in training, validation and test.
#   - model: graph_path is the file where this script saves the graph of the mesh,
#     which the model reads. It is built on every run.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np, torch
import matplotlib.pyplot as plt

from dataclasses import asdict
from pathlib     import Path

import pyLOM, pyLOM.NN, pyLOM.utils

device = pyLOM.NN.select_device("cpu") # Force CPU for this example, if left in blank it will automatically select the device


# Load configuration
cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),'configs','example_GNS_cylinder_config.yaml')
cfg      = pyLOM.NN.load_yaml(cfg_path)

exp_cfg       = cfg["experiment"]
dset_cfg      = cfg["datasets"]
data_cfg      = cfg["dataset_config"]
model_section = cfg["model"]
train_section = cfg["training"]

# Resolve input/output paths
dataset_path = Path(dset_cfg["dataset"])
graph_path   = Path(model_section["graph_path"])
results_path = Path(exp_cfg["results_path"])
pyLOM.NN.create_results_folder(str(results_path))
pyLOM.NN.create_results_folder(str(graph_path.parent),verbose=False)

# Build the graph from the mesh and save it in its own file
pyLOM.pprint(0, f"Building graph from mesh in: {dataset_path}")
mesh  = pyLOM.Mesh.load(str(dataset_path), mpio=False)
graph = pyLOM.NN.Graph.from_pyLOM_mesh(mesh=mesh,device=device)
graph.save(str(graph_path), mode="w")
pyLOM.pprint(0, f"Graph stored in: {graph_path}")

# Build the dataset, one sample per snapshot, and split its snapshots
mesh_shape = tuple(data_cfg["mesh_shape"]) if data_cfg.get("mesh_shape") is not None else (int(mesh.ncellsG),)

inputs_scaler = None
if bool(data_cfg.get("scale_inputs", False)):
    input_scaler_type = str(data_cfg.get("input_scaler_type", "none")).strip().lower()
    if input_scaler_type in {"none", ""}:
        inputs_scaler = None
    elif input_scaler_type == "minmax":
        inputs_scaler = pyLOM.NN.MinMaxScaler()
    elif input_scaler_type == "standard":
        inputs_scaler = pyLOM.NN.StandardScaler()
    elif input_scaler_type == "robust":
        inputs_scaler = pyLOM.NN.RobustScaler()
    else:
        pyLOM.utils.raiseError(f"Unsupported input_scaler_type='{input_scaler_type}'. Use: none|minmax|standard|robust")

outputs_scaler = None
if bool(data_cfg.get("scale_outputs", False)):
    output_scaler_type = str(data_cfg.get("output_scaler_type", "none")).strip().lower()
    if output_scaler_type in {"none", ""}:
        outputs_scaler = None
    elif output_scaler_type == "minmax":
        outputs_scaler = pyLOM.NN.MinMaxScaler()
    elif output_scaler_type == "standard":
        outputs_scaler = pyLOM.NN.StandardScaler()
    elif output_scaler_type == "robust":
        outputs_scaler = pyLOM.NN.RobustScaler()
    else:
        pyLOM.utils.raiseError(f"Unsupported output_scaler_type='{output_scaler_type}'. Use: none|minmax|standard|robust")

ds_kwargs = {
    "field_names": data_cfg["field_names"],
    "variables_names": data_cfg.get("variables_names", ["all"]),
    "add_variables": bool(data_cfg.get("add_variables", True)),
    "add_mesh_coordinates": bool(data_cfg.get("add_mesh_coordinates", False)),
    "mesh_shape": mesh_shape,
    "inputs_scaler": inputs_scaler,
    "outputs_scaler": outputs_scaler,
    "squeeze_last_dim": False,
    "channels_last": True,
}

dataset   = pyLOM.NN.Dataset.load(str(dataset_path), **ds_kwargs)
generator = torch.Generator().manual_seed(int(dset_cfg["seed"]))
td_train, td_val, td_test = dataset.get_splits(dset_cfg["splits"], generator=generator)
pyLOM.pprint(0, f"Snapshots: {len(td_train)} training, {len(td_val)} validation, {len(td_test)} test")

# Build model and training config
model_cfg = pyLOM.NN.dataclass_from_dict(pyLOM.NN.GNSModelConfig, model_section["config"], strict=True)
train_cfg = pyLOM.NN.dataclass_from_dict(pyLOM.NN.GNSTrainingConfig, train_section, strict=True)

model = pyLOM.NN.GNS.from_graph_path(config=model_cfg, graph_path=str(graph_path))

pipeline = pyLOM.NN.Pipeline(
    train_dataset=td_train,
    valid_dataset=td_val,
    test_dataset=td_test,
    model=model,
    training_params={"config": train_cfg},
)
logs = pipeline.run()

# Evaluate
y_pred = pipeline.model.predict(td_test, batch_size=train_cfg.dataloader.batch_size, node_batch_size=train_cfg.subgraph_loader.batch_size)
y_true = td_test[:][1]
y_true = dataset.inverse_scale_outputs(y_true)
y_pred = dataset.inverse_scale_outputs(y_pred)

y_true_np = np.asarray(y_true, dtype=np.float64)
y_pred_np = np.asarray(y_pred, dtype=np.float64)
y_true_flat = y_true_np.reshape(-1, y_true_np.shape[-1])
y_pred_flat = y_pred_np.reshape(-1, y_pred_np.shape[-1])

evaluator = pyLOM.NN.RegressionEvaluator()
metrics = evaluator(y_true_flat, y_pred_flat)
evaluator.print_metrics()

# Save results
out_dir = pyLOM.NN.save_experiment_artifacts(
    base_path=results_path,
    model=pipeline.model,
    metrics_dict={k: float(v) for k, v in metrics.items()},
    inputs_scaler=inputs_scaler,
    outputs_scaler=outputs_scaler,
    full_run_config={
        "experiment": exp_cfg,
        "datasets": dset_cfg,
        "dataset_config": data_cfg,
        "model": {"graph_path": str(graph_path), "config": asdict(model_cfg)},
        "training": asdict(train_cfg),
    },
    extra_files={},
    return_path=True,
)

out_dir = Path(out_dir)
fig, _, _ = pyLOM.NN.plot_train_test_loss(
    {"GNS": {"train": logs.get("train_loss", []), "val": logs.get("test_loss", [])}},
    save=True,
    save_path=str(out_dir / "train_test_loss.png"),
    show=False,
    yscale="log",
)
plt.close(fig)
pyLOM.NN.plot_true_vs_pred(y_true_flat, y_pred_flat, str(out_dir / "true_vs_pred.png"))

pyLOM.pprint(0, f"Artifacts saved in: {out_dir}")
pyLOM.cr_info()
