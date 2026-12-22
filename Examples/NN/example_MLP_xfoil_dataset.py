#!/usr/bin/env python
#
# Example of MLP with xfoil dataset.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import torch
import pyLOM, pyLOM.NN

device = pyLOM.NN.select_device("cpu") # Force CPU for this example, if left in blank it will automatically select the device


## Load datasets and set up the results output
DATAFILE = os.path.join('DATA','AIRFOIL.h5') # set the path to AIRFOIL.h5
OUTDIR   = os.path.join('out','MLP_xfoil_dataset')
pyLOM.NN.create_results_folder(OUTDIR)

d  = pyLOM.Dataset.load(DATAFILE)

input_scaler = pyLOM.NN.MinMaxScaler()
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

training_params = {
    "epochs": 250,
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
)

pipeline = pyLOM.NN.Pipeline(
    train_dataset=td_train,
    test_dataset=td_test,
    model=model,
    training_params=training_params,
)

training_logs = pipeline.run()


## check saving and loading the model
pipeline.model.save(os.path.join(OUTDIR,"model.pth"))
model = pyLOM.NN.MLP.load(os.path.join(OUTDIR, "model.pth"))
preds = model.predict(td_test, batch_size=250)

scaled_preds = output_scaler.inverse_transform([preds])[0]
scaled_y     = output_scaler.inverse_transform([td_test[:][1]])[0]


evaluator = pyLOM.NN.RegressionEvaluator()
evaluator(scaled_y, scaled_preds)
evaluator.print_metrics()

pyLOM.NN.plot_true_vs_pred(scaled_y, scaled_preds, os.path.join(OUTDIR, 'true_vs_pred.png'))
pyLOM.NN.plot_train_test_loss({'MLP': {'train': training_logs['train_loss']}}, save_path=os.path.join(OUTDIR, 'train_test_loss.png'), show=False)

pyLOM.cr_info()
pyLOM.show_plots()
