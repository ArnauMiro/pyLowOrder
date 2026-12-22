#!/usr/bin/env python
#
# Example of exporting a pyLOM MLP to C++.
#
# Trains an MLP on the XFoil dataset, exports it with torch.export (AOTInductor
# package) and saves the scalers and some reference points, which MLP_Eval.cpp
# uses to evaluate the model in C++ and compare it with Python.
# Run it from the folder that holds DATA, then follow the steps in MLP_Eval.cpp.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np, torch
import pyLOM, pyLOM.NN

# The exported package runs on the device of the model: CPU here, as MLP_Eval.cpp
device = pyLOM.NN.select_device("cpu")


## Parameters
DATAFILE = os.path.join('DATA','AIRFOIL.h5') # set the path to AIRFOIL.h5
OUTDIR   = os.path.join('out','MLP_export_xfoil')
NREF     = 8 # Number of test points written for the comparison in C++
pyLOM.NN.create_results_folder(OUTDIR)


## Load dataset and save the scalers, which C++ needs to scale the inputs and outputs
d = pyLOM.Dataset.load(DATAFILE)

input_scaler  = pyLOM.NN.MinMaxScaler()
output_scaler = pyLOM.NN.MinMaxScaler()
dataset = pyLOM.NN.Dataset(
    variables_out=(d['cp'],),
    variables_in=d.xyz,
    parameters=[d.get_variable('Re'), d.get_variable('AoA')],
    inputs_scaler=input_scaler,
    outputs_scaler=output_scaler,
    snapshots_by_column=True
)
td_train, td_test = dataset.get_splits_by_parameters([0.8, 0.2])
input_scaler.save(os.path.join(OUTDIR,'inputs_scaler.json'))
output_scaler.save(os.path.join(OUTDIR,'outputs_scaler.json'))


## Define and train the model
training_params = {
    "epochs": 100,
    "lr": 0.00015,
    "scheduler_class": torch.optim.lr_scheduler.StepLR,
    "scheduler_kwargs": {"step_size": 15, "gamma": 0.98},
    "batch_size": 512,
    "loss_fn": torch.nn.MSELoss(),
    "optimizer_class": torch.optim.Adam,
    "print_rate_epoch": 10,
}

sample_input, sample_output = td_train[0]
model = pyLOM.NN.MLP(
    input_size=sample_input.shape[0],
    output_size=sample_output.shape[0],
    hidden_size=128,
    n_layers=3,
    p_dropouts=0.1,
    device=device,
    seed=0,
)

pipeline = pyLOM.NN.Pipeline(
    train_dataset=td_train,
    test_dataset=td_test,
    model=model,
    training_params=training_params,
)
pipeline.run()


## Export the model (AOTInductor package, the batch size may change at inference)
model.export(os.path.join(OUTDIR,'model.pt2'))
pyLOM.pprint(0,'Model exported!')


## Reference points: inputs (x, y, Re, AoA) and the cp predicted in Python
x_ref, _ = td_test[:NREF]
model.eval()
with torch.no_grad():
    y_ref = model(x_ref.to(device)).cpu().numpy()
X  = input_scaler.inverse_transform(x_ref.numpy())
cp = output_scaler.inverse_transform([y_ref])[0]
np.savetxt(os.path.join(OUTDIR,'reference.txt'),np.hstack([X,cp]),fmt='%.9e',header='x y Re AoA cp')
pyLOM.pprint(0,'Reference points:\n',np.hstack([X,cp]))

pyLOM.cr_info()
